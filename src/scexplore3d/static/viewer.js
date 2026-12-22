// scExplore3D viewer: orthographic WebGL2 point cloud with exact view export.
// Shared by the standalone HTML page and the anywidget Jupyter widget.
// The screen coordinates ARE the saved projection: x = r0·p, y = r1·p for
// normalised coordinates p, so what you see is exactly what you export.

const SCHEMA = "scexplore3d.view/1";
const TAU = Math.PI * 2;
const DEG = Math.PI / 180;

const VIRIDIS = [
  [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142],
  [31, 158, 137], [53, 183, 121], [110, 206, 88], [181, 222, 43], [253, 231, 37],
];
// matplotlib Spectral_r, for genes, signature scores and other numeric values
const SPECTRAL_R = [
  [94, 79, 162], [50, 136, 189], [102, 194, 165], [171, 221, 164], [230, 245, 152], [255, 255, 191],
  [254, 224, 139], [253, 174, 97], [244, 109, 67], [213, 62, 79], [158, 1, 66],
];
const makeLut = (stops) => Array.from({ length: 256 }, (_, i) => {
  const t = (i / 255) * (stops.length - 1);
  const k = Math.min(Math.floor(t), stops.length - 2);
  const f = t - k;
  return stops[k].map((c, j) => Math.round(c + (stops[k + 1][j] - c) * f));
});
const LUT = makeLut(SPECTRAL_R);
const MAP_LUT = makeLut(VIRIDIS);
const NA_RGB = [200, 200, 200];
const LABEL_FREE_RGB = [70, 95, 130];

// ---------- small helpers ----------
function b64bytes(text) {
  const binary = atob(text);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);
  return out;
}
const decodeF32 = (t) => new Float32Array(b64bytes(t).buffer);
const decodeI16 = (t) => new Int16Array(b64bytes(t).buffer);

let colorParser = null;
function parseColor(value) {
  let hex = String(value).trim();
  if (!/^#([0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})$/i.test(hex)) {
    colorParser = colorParser || document.createElement("canvas").getContext("2d");
    colorParser.fillStyle = "#888888";
    colorParser.fillStyle = hex;
    hex = colorParser.fillStyle;
  }
  if (hex.length === 4) hex = "#" + [...hex.slice(1)].map((c) => c + c).join("");
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
}
const rgbCss = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;

function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- 3D maths (row-major 3x3 as arrays of rows) ----------
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const scaleV = (a, s) => a.map((v) => v * s);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const unit = (a) => scaleV(a, 1 / Math.hypot(...a));
const identity = () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
function matMul(A, B) {
  return A.map((row) => [0, 1, 2].map((j) => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
}
function rotation(axis, angle) {
  const [x, y, z] = unit(axis);
  const c = Math.cos(angle), s = Math.sin(angle), C = 1 - c;
  return [
    [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
    [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
    [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
  ];
}
function orthonormalize(R) {
  const r0 = unit(R[0]);
  const r1 = unit(sub(R[1], scaleV(r0, dot(R[1], r0))));
  return [r0, r1, cross(r0, r1)];
}
// Rows: screen-right, screen-up, toward-viewer. `d` points from the origin to the viewer.
function lookAlong(d, upHint) {
  const r2 = unit(d);
  let up = sub(upHint, scaleV(r2, dot(upHint, r2)));
  if (Math.hypot(...up) < 1e-6) {
    const alt = Math.abs(r2[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    up = sub(alt, scaleV(r2, dot(alt, r2)));
  }
  const r1 = unit(up);
  return [cross(r1, r2), r1, r2];
}
const SNAPS = {
  xy: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  xz: [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
  yz: [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
};

// ---------- WebGL ----------
const VERTEX = `#version 300 es
in vec3 aPos;
in vec4 aColor;
uniform mat3 uR;
uniform vec2 uScale;
uniform vec2 uPan;
uniform float uFlip;
uniform float uSize;
uniform float uFog;
uniform float uDepth;
uniform float uAlpha;
uniform vec3 uBg;
out vec4 vColor;
void main() {
  vec3 p = uR * aPos;
  p.x *= uFlip;
  float depth = p.z / 1.75;
  gl_Position = vec4(p.x * uScale.x + uPan.x, p.y * uScale.y + uPan.y, -depth * uDepth, 1.0);
  gl_PointSize = uSize;
  float nearness = clamp((depth + 1.0) * 0.5, 0.0, 1.0);
  vColor = vec4(mix(aColor.rgb, uBg, uFog * uDepth * (1.0 - nearness)), aColor.a * uAlpha);
}`;
const FRAGMENT = `#version 300 es
precision mediump float;
in vec4 vColor;
out vec4 outColor;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  if (dot(d, d) > 0.25 || vColor.a < 0.004) discard;
  outColor = vColor;
}`;
function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
  return shader;
}

const TEMPLATE = `
<div class="va-toolbar">
  <label>Embedding <select class="va-emb"></select></label>
  <label>Colour <select class="va-color"></select></label>
  <button class="va-labelfree" aria-pressed="false" title="Show every cell in one colour and hide the legend and labels">Label-free</button>
  <span class="va-group"><span class="va-muted">Snap</span>
    <button data-snap="xy" title="Look along axis 3">1–2</button><button data-snap="xz" title="Look along axis 2">1–3</button><button data-snap="yz" title="Look along axis 1">2–3</button></span>
  <span class="va-group">
    <button class="va-roll" data-deg="15" title="Rotate the image 15° anticlockwise (Q)">⟲</button>
    <button class="va-roll" data-deg="-15" title="Rotate the image 15° clockwise (E)">⟳</button>
    <button class="va-level" title="Rotate the image so the longest axis of the cloud is horizontal">Level</button>
    <button class="va-mirror" aria-pressed="false" title="Mirror the image left–right">Mirror</button></span>
  <button class="va-mode" aria-pressed="false" title="Show the view as a normal 2D scatter plot of the exported coordinates: no depth, points drawn in random order">Flat 2D (random order)</button>
  <label>Point size <input type="range" class="va-size" min="0.5" max="12" step="0.5"></label>
  <label>Opacity <input type="range" class="va-alpha" min="0.05" max="1" step="0.05" value="1"></label>
  <label class="va-fog-label" title="Fade distant points (3D drawing only)">Depth cue <input type="range" class="va-fog" min="0" max="0.9" step="0.05" value="0.45"></label>
  <span class="va-group">
    <button class="va-save va-primary">Save view</button>
    <button class="va-use va-primary" hidden>Use in Python</button>
    <button class="va-load">Load view</button>
    <button class="va-png">PNG</button>
    <button class="va-reset">Reset</button>
    <input type="file" class="va-file" accept=".json,application/json" hidden></span>
</div>
<div class="va-main">
  <div class="va-stage" tabindex="0">
    <canvas class="va-gl"></canvas><canvas class="va-overlay"></canvas>
    <div class="va-status" role="status"></div>
    <div class="va-hint">Drag: rotate · Shift+drag: spin in plane · Wheel: zoom · Right/Ctrl+drag: pan · Arrows, Q/E: fine steps</div>
  </div>
  <div class="va-side">
    <section class="va-score-box">
      <h4>View score <span class="va-score-mode"><button data-mode="free" aria-pressed="true"
        title="Neighbours in the reference space (e.g. PCA) kept in 2D; does not use annotations">Label-free</button><button data-mode="labels"
        aria-pressed="false" title="How well the categories of the current colour are separated in 2D">By colour</button></span></h4>
      <canvas class="va-map" title="Neighbour preservation for every viewing direction. Click or drag to look from there."></canvas>
      <div class="va-score-text"></div>
      <div class="va-row"><button class="va-best">Best view</button><button class="va-next">Next good view</button></div>
    </section>
    <section class="va-gene-box" hidden>
      <h4>Genes <span class="va-muted">(one gene, or several for a signature score)</span></h4>
      <div class="va-gene-row">
        <input class="va-genes" type="text" placeholder="e.g. CD14, or CD8A CD8B GZMK NKG7" spellcheck="false" autocomplete="off"
          title="One gene: colour by its expression. Several genes (separated by spaces or commas): colour by their signature score (sc.tl.score_genes method)">
        <button class="va-gene-go">Show</button><datalist class="va-gene-list"></datalist>
      </div>
      <div class="va-gene-legend"></div>
      <div class="va-chips"></div>
    </section>
    <section class="va-legend-box">
      <h4 class="va-legend-title">Legend</h4>
      <div class="va-legend"></div>
    </section>
  </div>
</div>`;

function render({ model, el }) {
  const payload = model.get("data");
  const standalone = !!model.get("standalone");
  el.classList.add("va-root");
  el.innerHTML = TEMPLATE;
  const $ = (s) => el.querySelector(s);
  const $$ = (s) => [...el.querySelectorAll(s)];
  const stage = $(".va-stage"), glCanvas = $(".va-gl"), overlay = $(".va-overlay"), mapCanvas = $(".va-map");
  if (!standalone) el.style.setProperty("--va-stage-h", (model.get("height") || 620) + "px");
  const status = (text) => ($(".va-status").textContent = text);

  const gl = glCanvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true, alpha: false });
  if (!gl) {
    status("WebGL2 is not available in this browser, so the viewer cannot draw.");
    return () => {};
  }
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const U = {};
  for (const name of ["uR", "uScale", "uPan", "uFlip", "uSize", "uFog", "uDepth", "uAlpha", "uBg"]) U[name] = gl.getUniformLocation(program, name);
  const posBuffer = gl.createBuffer(), colorBuffer = gl.createBuffer(), indexBuffer = gl.createBuffer();
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const aPos = gl.getAttribLocation(program, "aPos"), aColor = gl.getAttribLocation(program, "aColor");
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
  gl.enableVertexAttribArray(aColor);
  gl.vertexAttribPointer(aColor, 4, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
  const BG = [1, 1, 1];

  // ---------- state ----------
  const n = payload.n_display;
  const keys = Object.keys(payload.embeddings);
  // annotations first (the Colour menu), then genes from `color` (the gene box)
  const colors = [...(payload.colors || []).filter((c) => !c.gene), ...(payload.colors || []).filter((c) => c.gene)];
  const nPayloadColors = colors.filter((c) => !c.gene).length;
  const random = mulberry32(12345);
  const randomOrder = new Uint32Array(n);
  for (let i = 0; i < n; i++) randomOrder[i] = i;
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [randomOrder[i], randomOrder[j]] = [randomOrder[j], randomOrder[i]];
  }
  const decoded = {};
  const rotations = {};
  const state = {
    key: keys[0], R: identity(), flip: 1, zoom: 1, pan: [0, 0],
    colorIndex: nPayloadColors ? 0 : -1, labelFree: nPayloadColors === 0, flat: false,
    hidden: {}, size: Math.max(1, Math.min(10, Math.sqrt(150000 / Math.max(n, 1)))),
    alpha: 1, fog: 0.45, goodIndex: -1, scoreMode: "free",
  };
  $(".va-size").value = state.size;

  const embedding = () => payload.embeddings[state.key];
  function positions() {
    if (!decoded[state.key]) decoded[state.key] = decodeF32(embedding().data);
    return decoded[state.key];
  }

  // ---------- colours and legend ----------
  const colorCache = {};
  const isGene = (index) => index >= nPayloadColors;
  const gradientHtml = (entry) => {
    const stops = LUT.filter((_, i) => i % 32 === 0 || i === 255).map(rgbCss).join(",");
    return `<div class="va-gradient" style="background:linear-gradient(to right,${stops})"></div>
      <div class="va-gradient-labels"><span>${entry.vmin.toPrecision(3)}</span><span>${entry.vmax.toPrecision(3)}</span></div>`;
  };
  function colorData(index) {
    if (colorCache[index]) return colorCache[index];
    const entry = colors[index];
    const out = { entry };
    if (entry.kind === "categorical") {
      out.codes = decodeI16(entry.codes);
      out.rgb = entry.palette.map(parseColor);
      out.counts = new Array(entry.categories.length).fill(0);
      let missing = 0;
      for (const c of out.codes) c >= 0 ? out.counts[c]++ : missing++;
      out.missing = missing;
    } else {
      out.values = entry.bytes || b64bytes(entry.values);
      const order = Uint32Array.from(randomOrder);
      order.sort((a, b) => (out.values[a] === 255 ? -1 : out.values[a]) - (out.values[b] === 255 ? -1 : out.values[b]));
      out.order = order;
    }
    return (colorCache[index] = out);
  }
  function uploadColors() {
    const rgba = new Uint8Array(n * 4);
    let order = randomOrder;
    if (state.labelFree || state.colorIndex < 0) {
      for (let i = 0; i < n; i++) rgba.set([...LABEL_FREE_RGB, 255], i * 4);
    } else {
      const data = colorData(state.colorIndex);
      const hidden = state.hidden[state.colorIndex] || new Set();
      if (data.entry.kind === "categorical") {
        for (let i = 0; i < n; i++) {
          const c = data.codes[i];
          const rgb = c >= 0 ? data.rgb[c] : NA_RGB;
          rgba.set([rgb[0], rgb[1], rgb[2], hidden.has(c) ? 0 : 255], i * 4);
        }
      } else {
        for (let i = 0; i < n; i++) {
          const v = data.values[i];
          rgba.set([...(v === 255 ? NA_RGB : LUT[Math.round((v / 254) * 255)]), 255], i * 4);
        }
        order = data.order;
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, rgba, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, order, gl.STATIC_DRAW);
    renderLegend();
    requestDraw();
  }
  function renderLegend() {
    const box = $(".va-legend"), title = $(".va-legend-title");
    box.innerHTML = "";
    if (state.labelFree || state.colorIndex < 0) {
      renderGeneBox();
      title.textContent = "Legend";
      box.innerHTML = `<p class="va-muted">Label-free mode: all ${n.toLocaleString()} cells in one colour. Choose the view from structure alone, then switch labels back on to check it.</p>`;
      return;
    }
    renderGeneBox();
    if (isGene(state.colorIndex)) {
      title.textContent = "Legend";
      box.innerHTML = `<p class="va-muted">Cells are coloured by the gene box above. Choose a colour in the menu above to show labels again.</p>`;
      return;
    }
    const data = colorData(state.colorIndex);
    title.textContent = data.entry.name;
    if (data.entry.kind === "continuous") {
      box.innerHTML = `${gradientHtml(data.entry)}
        <p class="va-muted">Upper limit is the 99.5th percentile; high values are drawn on top in 2D preview.</p>`;
      return;
    }
    const hidden = (state.hidden[state.colorIndex] = state.hidden[state.colorIndex] || new Set());
    const actions = document.createElement("div");
    actions.className = "va-legend-actions";
    actions.innerHTML = `<button class="va-link" data-act="all">show all</button><button class="va-link" data-act="none">hide all</button>`;
    actions.onclick = (event) => {
      const act = event.target.dataset.act;
      if (!act) return;
      hidden.clear();
      if (act === "none") data.entry.categories.forEach((_, c) => hidden.add(c));
      uploadColors();
    };
    box.appendChild(actions);
    const items = document.createElement("div");
    items.className = "va-legend-items" + (data.entry.categories.length > 12 ? " va-multi" : "");
    box.appendChild(items);
    data.entry.categories.forEach((name, c) => {
      const item = document.createElement("button");
      item.className = "va-legend-item" + (hidden.has(c) ? " va-off" : "");
      item.title = "Click: show/hide · Double-click: show only this";
      item.innerHTML = `<span class="va-swatch" style="background:${rgbCss(data.rgb[c])}"></span><span class="va-name"></span><span class="va-count">${data.counts[c].toLocaleString()}</span>`;
      item.querySelector(".va-name").textContent = name;
      let timer = null;
      item.onclick = () => {
        clearTimeout(timer);
        timer = setTimeout(() => { hidden.has(c) ? hidden.delete(c) : hidden.add(c); uploadColors(); }, 220);
      };
      item.ondblclick = () => {
        clearTimeout(timer);
        hidden.clear();
        data.entry.categories.forEach((_, other) => other !== c && hidden.add(other));
        uploadColors();
      };
      items.appendChild(item);
    });
    const note = document.createElement("p");
    note.className = "va-muted";
    note.textContent = "Hiding categories only affects the display; saved views always project every cell.";
    box.appendChild(note);
  }

  // ---------- drawing ----------
  let frame = null;
  const requestDraw = () => { if (frame === null) frame = requestAnimationFrame(draw); };
  function draw() {
    frame = null;
    const width = glCanvas.width, height = glCanvas.height;
    gl.viewport(0, 0, width, height);
    gl.clearColor(...BG, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (state.flat) gl.disable(gl.DEPTH_TEST);
    else { gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); }
    const R = state.R;
    gl.uniformMatrix3fv(U.uR, false, [R[0][0], R[1][0], R[2][0], R[0][1], R[1][1], R[2][1], R[0][2], R[1][2], R[2][2]]);
    const fit = 0.92 * Math.min(width, height) * state.zoom;
    gl.uniform2f(U.uScale, fit / width, fit / height);
    gl.uniform2f(U.uPan, state.pan[0], state.pan[1]);
    gl.uniform1f(U.uFlip, state.flip);
    gl.uniform1f(U.uSize, state.size * (window.devicePixelRatio || 1));
    gl.uniform1f(U.uFog, state.fog);
    gl.uniform1f(U.uDepth, state.flat ? 0 : 1);
    gl.uniform1f(U.uAlpha, state.alpha);
    gl.uniform3f(U.uBg, ...BG);
    gl.bindVertexArray(vao);
    gl.drawElements(gl.POINTS, n, gl.UNSIGNED_INT, 0);
    drawGizmo();
    drawScores();
  }
  function drawGizmo() {
    const ctx = overlay.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    const origin = [44, overlay.height / dpr - 44], length = 30;
    const axes = [0, 1, 2].map((j) => ({ j, x: state.flip * state.R[0][j], y: state.R[1][j], z: state.R[2][j] }));
    axes.sort((a, b) => a.z - b.z);
    const hues = ["#d1495b", "#2e9d57", "#3a6fd8"];
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const a of axes) {
      const end = [origin[0] + a.x * length, origin[1] - a.y * length];
      ctx.globalAlpha = a.z < 0 ? 0.45 : 1;
      ctx.strokeStyle = ctx.fillStyle = hues[a.j];
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(...origin); ctx.lineTo(...end); ctx.stroke();
      ctx.fillText(String(a.j + 1), origin[0] + a.x * (length + 9), origin[1] - a.y * (length + 9));
    }
    ctx.globalAlpha = 1;
  }

  // ---------- label-free view scores ----------
  const mapCache = {};
  function labelName() {
    if (state.labelFree || state.colorIndex < 0 || isGene(state.colorIndex)) return null;
    const entry = colors[state.colorIndex];
    return entry.kind === "categorical" ? entry.name : null;
  }
  function scoreInfo() {
    const entry = payload.scores && payload.scores[state.key];
    if (!entry) return null;
    let values = entry.values, value3d = entry.value_3d, label = null;
    if (state.scoreMode === "labels") {
      label = labelName();
      const stored = label && entry.labels && entry.labels[label];
      if (!stored) return { missing: true, label };
      values = stored.values;
      value3d = stored.value_3d;
    }
    const cacheKey = `${state.key}|${label}`;
    if (mapCache[cacheKey]) return mapCache[cacheKey];
    const count = values.length;
    const directions = [];
    for (let i = 0; i < count; i++) directions.push(entry.directions.slice(i * 3, i * 3 + 3));
    const low = Math.min(...values), high = Math.max(...values);
    const ranked = [...values.keys()].sort((a, b) => values[b] - values[a]);
    const good = [];
    for (const i of ranked) {
      if (good.every((g) => Math.abs(dot(directions[g], directions[i])) < Math.cos(25 * DEG))) good.push(i);
      if (good.length === 6) break;
    }
    return (mapCache[cacheKey] = { entry, values, value3d, label, directions, low, high, ranked, good });
  }
  const canonical = () => (state.R[2][2] < 0 ? scaleV(state.R[2], -1) : state.R[2]);
  function nearestDirection(info, d) {
    let best = 0, bestDot = -2;
    info.directions.forEach((v, i) => { const s = dot(v, d); if (s > bestDot) { bestDot = s; best = i; } });
    return best;
  }
  function mapGeometry() {
    const dpr = window.devicePixelRatio || 1;
    const size = mapCanvas.clientWidth || 200;
    if (mapCanvas.width !== Math.round(size * dpr)) { mapCanvas.width = mapCanvas.height = Math.round(size * dpr); }
    return { dpr, size, c: size / 2, r: size / 2 - 16 };
  }
  function drawScores() {
    const info = scoreInfo();
    $(".va-score-box").classList.toggle("va-empty", !info || !!info.missing);
    $(".va-score-box").classList.toggle("va-noscores", !info);
    if (!info) {
      $(".va-score-text").innerHTML = `<span class="va-muted">No view scores for this embedding. Compute them with <code>scexplore3d.score_views(adata, "${state.key}")</code> or pass <code>scores=True</code>.</span>`;
      return;
    }
    if (info.missing) {
      $(".va-score-text").innerHTML = info.label
        ? `<span class="va-muted">No separation scores for <code>${info.label}</code>.</span>`
        : `<span class="va-muted">Choose an annotation in the Colour menu (for example a cell type column) to score views by how well its categories are separated.</span>`;
      return;
    }
    const { dpr, size, c, r } = mapGeometry();
    const ctx = mapCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    const dotRadius = (r / Math.sqrt(info.directions.length)) * 1.15;
    info.directions.forEach((d, i) => {
      const s = 1 / Math.sqrt(1 + d[2]);
      const t = (info.values[i] - info.low) / (info.high - info.low || 1);
      ctx.fillStyle = rgbCss(MAP_LUT[Math.round(t * 255)]);
      ctx.beginPath(); ctx.arc(c + d[0] * s * r, c - d[1] * s * r, dotRadius, 0, TAU); ctx.fill();
    });
    ctx.strokeStyle = "#8894a0"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(c, c, r + dotRadius, 0, TAU); ctx.stroke();
    ctx.fillStyle = "#52606b"; ctx.font = "10px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("1", size - 6, c);
    ctx.fillText("2", c, 6);
    const d = canonical(), s = 1 / Math.sqrt(1 + d[2]);
    const mx = c + d[0] * s * r, my = c - d[1] * s * r;
    ctx.lineWidth = 3; ctx.strokeStyle = "#ffffff"; ctx.beginPath(); ctx.arc(mx, my, 6, 0, TAU); ctx.stroke();
    ctx.lineWidth = 1.5; ctx.strokeStyle = "#111"; ctx.beginPath(); ctx.arc(mx, my, 6, 0, TAU); ctx.stroke();

    const current = nearestDirection(info, d);
    const value = info.values[current];
    const rank = info.ranked.indexOf(current) + 1;
    const extras = info.label ? "" : Object.entries(info.entry.native_2d || {})
      .map(([k, v]) => `<div>${k} (native 2D): <b>${v.toFixed(3)}</b></div>`).join("");
    const explain = info.label
      ? `Separation of <code>${info.label}</code>: share of each cell's ${info.entry.n_neighbors} nearest neighbours in 2D with the same label, averaged over categories (${info.entry.n_cells.toLocaleString()} sampled cells).`
      : `Fraction of each cell's ${info.entry.n_neighbors} nearest neighbours in <code>${info.entry.reference}</code> kept in 2D (${info.entry.n_cells.toLocaleString()} sampled cells).`;
    $(".va-score-text").innerHTML = `
      <div>This view: <b>${value.toFixed(3)}</b> <span class="va-muted">(rank ${rank}/${info.directions.length})</span></div>
      <div>Best view: <b>${info.high.toFixed(3)}</b> · worst: ${info.low.toFixed(3)}</div>
      <div>3D embedding itself: <b>${info.value3d.toFixed(3)}</b></div>${extras}
      <div class="va-muted">${explain}</div>`;
  }
  function currentScore() {
    const info = scoreInfo();
    if (!info || info.missing) return undefined;
    const i = nearestDirection(info, canonical());
    return {
      metric: info.label ? "label_separation" : info.entry.metric, labels: info.label || undefined,
      value: info.values[i], best_value: info.high,
      rank: info.ranked.indexOf(i) + 1, n_directions: info.directions.length,
      reference: info.entry.reference, n_neighbors: info.entry.n_neighbors,
    };
  }
  function lookFrom(d) {
    state.R = lookAlong(d, state.R[1]);
    requestDraw();
  }

  // ---------- view records ----------
  function currentView() {
    const R = orthonormalize(state.R);
    const e = embedding();
    return {
      schema: SCHEMA,
      scexplore3d_version: payload.scexplore3d_version,
      created: new Date().toISOString(),
      embedding_key: state.key,
      dims: [0, 1, 2],
      n_cells: payload.n_cells,
      cell_ids_sha256: payload.cell_ids_sha256,
      embedding_sha256: e.sha256,
      normalization: { center: e.center, scale: e.scale },
      basis: [scaleV(R[0], state.flip), R[1]],
      view_direction: R[2],
      mirrored: state.flip < 0,
      score: currentScore(),
      display: {
        color_by: state.labelFree || state.colorIndex < 0 ? null : colors[state.colorIndex].name,
        label_free: state.labelFree, flat_preview: state.flat, zoom: state.zoom, pan: state.pan,
        point_size: state.size, opacity: state.alpha,
      },
    };
  }
  function applyView(view, quiet) {
    if (!view || !view.basis) return false;
    if (view.embedding_key && !(view.embedding_key in payload.embeddings)) {
      status(`View is for ${view.embedding_key}, which is not in this viewer.`);
      return false;
    }
    if (view.embedding_key) switchEmbedding(view.embedding_key, false);
    const [b0, b1] = view.basis;
    const mirrored = view.mirrored ?? (view.view_direction ? dot(cross(b0, b1), view.view_direction) < 0 : false);
    state.flip = mirrored ? -1 : 1;
    const r0 = scaleV(b0, state.flip);
    state.R = orthonormalize([r0, b1, cross(r0, b1)]);
    if (view.display) {
      if (view.display.zoom) state.zoom = view.display.zoom;
      if (view.display.pan) state.pan = [...view.display.pan];
    }
    $(".va-mirror").setAttribute("aria-pressed", String(state.flip < 0));
    const mismatch = view.embedding_sha256 && view.embedding_sha256 !== embedding().sha256;
    if (!quiet || mismatch) status(mismatch ? "Loaded view, but its embedding checksum differs from this data." : "View loaded.");
    requestDraw();
    return true;
  }
  function download(name, href) {
    const a = document.createElement("a");
    a.href = href; a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
  }

  // ---------- controls ----------
  function switchEmbedding(key, restore = true) {
    rotations[state.key] = { R: state.R, flip: state.flip };
    state.key = key;
    $(".va-emb").value = key;
    const saved = restore && rotations[key];
    state.R = saved ? saved.R : identity();
    state.flip = saved ? saved.flip : 1;
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, positions(), gl.STATIC_DRAW);
    const e = embedding();
    status(`${payload.n_cells.toLocaleString()} cells` + (n < payload.n_cells ? ` (${n.toLocaleString()} shown)` : "") +
      ` · ${key}` + (e.n_dims > 3 ? ` (first 3 of ${e.n_dims} dimensions)` : ""));
    requestDraw();
  }
  const embSelect = $(".va-emb");
  for (const key of keys) embSelect.add(new Option(key, key));
  embSelect.onchange = () => switchEmbedding(embSelect.value);

  const colorSelect = $(".va-color");
  colors.forEach((c, i) => { if (!isGene(i)) colorSelect.add(new Option(c.name, String(i))); });
  colorSelect.add(new Option("— none —", "-1"));
  const geneOption = new Option("gene box", "gene");
  geneOption.hidden = true;
  colorSelect.add(geneOption);
  colorSelect.value = String(state.colorIndex);
  colorSelect.onchange = () => {
    if (colorSelect.value === "gene") {  // browsers that show hidden options
      if (colors.length > nPayloadColors) showGeneEntry(colors.length - 1);
      else colorSelect.value = String(state.colorIndex);
      return;
    }
    state.colorIndex = Number(colorSelect.value);
    state.labelFree = false;
    $(".va-labelfree").setAttribute("aria-pressed", "false");
    uploadColors();
  };
  $(".va-labelfree").onclick = (event) => {
    state.labelFree = !state.labelFree;
    event.currentTarget.setAttribute("aria-pressed", String(state.labelFree));
    colorSelect.disabled = state.labelFree;
    uploadColors();
  };
  $(".va-labelfree").setAttribute("aria-pressed", String(state.labelFree));
  colorSelect.disabled = state.labelFree;

  // ---------- genes and signature scores ----------
  // Widget: Python looks up any gene and runs sc.tl.score_genes. Standalone page:
  // genes stored in the file (uint8 per gene), scored with the same method here.
  const expression = payload.expression || null;
  const live = typeof model.send === "function";  // widget or `scexplore3d serve`
  const geneNames = live ? payload.gene_names || [] : expression ? expression.genes : [];
  const geneInput = $(".va-genes"), geneList = $(".va-gene-list");
  geneList.id = "va-genes-" + Math.random().toString(36).slice(2);
  geneInput.setAttribute("list", geneList.id);
  $(".va-gene-box").hidden = geneNames.length === 0 && colors.length === nPayloadColors;
  $(".va-gene-row").hidden = geneNames.length === 0;
  const exactGene = new Map(geneNames.map((g, i) => [g, i]));
  const lowerGene = new Map();
  geneNames.forEach((g, i) => { if (!lowerGene.has(g.toLowerCase())) lowerGene.set(g.toLowerCase(), i); });
  const findGene = (g) => (exactGene.has(g) ? exactGene.get(g) : lowerGene.get(g.toLowerCase()));
  geneInput.oninput = () => {
    const text = geneInput.value;
    const cut = Math.max(text.lastIndexOf(","), text.lastIndexOf(" "));
    const head = text.slice(0, cut + 1), prefix = text.slice(cut + 1).toLowerCase();
    geneList.innerHTML = "";
    if (!prefix) return;
    let count = 0;
    for (const g of geneNames) {
      if (!g.toLowerCase().startsWith(prefix)) continue;
      const option = document.createElement("option");
      option.value = head + g;
      geneList.appendChild(option);
      if (++count === 20) break;
    }
  };

  let matrixPromise = null;
  function expressionMatrix() {
    if (!matrixPromise) {
      matrixPromise = (async () => {
        const stream = new Blob([b64bytes(expression.data)]).stream().pipeThrough(new DecompressionStream("gzip"));
        return new Uint8Array(await new Response(stream).arrayBuffer());
      })();
    }
    return matrixPromise;
  }
  function geneValues(matrix, g) {
    const low = expression.vmin[g], step = (expression.vmax[g] - low) / 255;
    const row = matrix.subarray(g * n, (g + 1) * n), out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = low + row[i] * step;
    return out;
  }
  let geneMeans = null;
  function scoreGenes(matrix, list) {
    // sc.tl.score_genes: mean of the genes minus mean of control genes drawn from
    // the same expression bins (25 bins, 50 control genes per bin)
    const G = expression.genes.length;
    if (!geneMeans) {
      geneMeans = new Float64Array(G);
      for (let g = 0; g < G; g++) {
        const row = matrix.subarray(g * n, (g + 1) * n);
        let sum = 0;
        for (let i = 0; i < n; i++) sum += row[i];
        geneMeans[g] = expression.vmin[g] + ((sum / n) * (expression.vmax[g] - expression.vmin[g])) / 255;
      }
    }
    const sorted = Float64Array.from(geneMeans).sort();
    const below = (v) => { let a = 0, b = G; while (a < b) { const m = (a + b) >> 1; sorted[m] < v ? (a = m + 1) : (b = m); } return a; };
    const nItems = Math.max(1, Math.round(G / 24));
    const cut = Array.from(geneMeans, (v) => Math.floor((below(v) + 1) / nItems));
    const inList = new Set(list), control = new Set(), rng = mulberry32(0);
    for (const c of new Set(list.map((g) => cut[g]))) {
      const pool = [];
      for (let g = 0; g < G; g++) if (cut[g] === c && !inList.has(g)) pool.push(g);
      for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
      pool.slice(0, 50).forEach((g) => control.add(g));
    }
    const values = new Float64Array(n);
    const add = (genes, sign) => {
      for (const g of genes) {
        const v = geneValues(matrix, g);
        for (let i = 0; i < n; i++) values[i] += (sign * v[i]) / genes.length;
      }
    };
    add(list, 1);
    if (control.size) add([...control], -1);
    return { values, nControl: control.size };
  }
  function continuousEntry(name, values) {
    const finite = Array.from(values).filter(Number.isFinite).sort((a, b) => a - b);
    if (!finite.length) return null;
    const vmin = finite[0];
    let vmax = finite[Math.round(0.995 * (finite.length - 1))];
    if (vmax <= vmin) vmax = finite[finite.length - 1];
    const span = vmax > vmin ? vmax - vmin : 1, bytes = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      bytes[i] = Number.isFinite(values[i]) ? Math.round(Math.min(1, Math.max(0, (values[i] - vmin) / span)) * 254) : 255;
    }
    return { name, kind: "continuous", vmin, vmax, bytes };
  }
  const scoreName = (genes) => "score: " + (genes.length <= 4 ? genes.join("+") : `${genes.slice(0, 3).join("+")}+${genes.length - 3} more`);
  function showGeneEntry(index) {
    state.colorIndex = index;
    state.labelFree = false;
    $(".va-labelfree").setAttribute("aria-pressed", "false");
    colorSelect.disabled = false;
    colorSelect.value = "gene";
    uploadColors();
  }
  function addColor(entry, text) {
    if (!entry) { status("No finite values to show."); return; }
    entry.note = text || "";
    let index = colors.findIndex((c, i) => isGene(i) && c.name === entry.name);
    if (index < 0) {
      index = colors.push(entry) - 1;
    } else {
      colors[index] = entry;
      delete colorCache[index];
    }
    showGeneEntry(index);
  }
  function renderGeneBox() {
    const active = !state.labelFree && isGene(state.colorIndex) ? colors[state.colorIndex] : null;
    $(".va-gene-legend").innerHTML = active
      ? `<div class="va-gene-name">${active.name.replace(/</g, "&lt;")}</div>${gradientHtml(active)}<p class="va-muted">${(active.note || "Expression").replace(/</g, "&lt;")}</p>`
      : "";
    const chips = $(".va-chips");
    chips.innerHTML = "";
    for (let i = colors.length - 1; i >= nPayloadColors; i--) {
      const chip = document.createElement("button");
      chip.textContent = colors[i].name;
      chip.setAttribute("aria-pressed", String(colors[i] === active));
      chip.onclick = () => showGeneEntry(i);
      chips.appendChild(chip);
    }
  }
  async function showGenes() {
    const genes = [...new Set(geneInput.value.split(/[\s,;]+/).filter(Boolean))];
    if (!genes.length) return;
    if (live) {
      status(genes.length > 1 ? `Computing the signature score of ${genes.length} genes in Python…` : `Loading ${genes[0]}…`);
      model.send({ type: "genes", genes });
      return;
    }
    const found = [], missing = [];
    for (const g of genes) { const i = findGene(g); i === undefined ? missing.push(g) : found.push(i); }
    const unique = [...new Set(found)];
    const note = missing.length ? ` (not in this file: ${missing.join(", ")})` : "";
    if (!unique.length) { status(`Not in this file: ${missing.join(", ")}`); return; }
    status("Reading expression…");
    const matrix = await expressionMatrix();
    status("");
    if (unique.length === 1) {
      const name = expression.genes[unique[0]];
      addColor(continuousEntry(name, geneValues(matrix, unique[0])), `Expression${note}`);
    } else {
      const result = scoreGenes(matrix, unique);
      addColor(continuousEntry(scoreName(unique.map((g) => expression.genes[g])), result.values),
        `Signature score of ${unique.length} genes (sc.tl.score_genes method, ${result.nControl} control genes from the ` +
        `${expression.genes.length.toLocaleString()} genes in this file)${note}`);
    }
  }
  $(".va-gene-go").onclick = showGenes;
  geneInput.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Enter") showGenes(); });
  const onMessage = (msg) => {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "color") { status(""); addColor(msg.entry, msg.note); }
    else if (msg.type === "error") status(msg.message);
  };
  if (live && model.on) model.on("msg:custom", onMessage);

  $$("[data-snap]").forEach((b) => (b.onclick = () => { state.R = SNAPS[b.dataset.snap].map((r) => [...r]); requestDraw(); }));
  const roll = (radians) => { state.R = orthonormalize(matMul(rotation([0, 0, 1], radians * state.flip), state.R)); requestDraw(); };
  $$(".va-roll").forEach((b) => (b.onclick = () => roll(Number(b.dataset.deg) * DEG)));
  $(".va-mirror").onclick = (event) => {
    state.flip *= -1;
    event.currentTarget.setAttribute("aria-pressed", String(state.flip < 0));
    requestDraw();
  };
  $(".va-level").onclick = () => {
    const p = positions(), step = Math.max(1, Math.floor(n / 20000)), R = state.R;
    let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, m = 0;
    for (let i = 0; i < n; i += step) {
      const q = [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
      const x = state.flip * dot(R[0], q), y = dot(R[1], q);
      sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; m++;
    }
    const cxx = sxx / m - (sx / m) ** 2, cyy = syy / m - (sy / m) ** 2, cxy = sxy / m - (sx / m) * (sy / m);
    roll(-0.5 * Math.atan2(2 * cxy, cxx - cyy));
  };
  $(".va-mode").onclick = (event) => {
    state.flat = !state.flat;
    event.currentTarget.setAttribute("aria-pressed", String(state.flat));
    $(".va-fog").disabled = state.flat;
    requestDraw();
  };
  $(".va-size").oninput = (event) => { state.size = Number(event.target.value); requestDraw(); };
  $(".va-alpha").oninput = (event) => { state.alpha = Number(event.target.value); requestDraw(); };
  $(".va-fog").oninput = (event) => { state.fog = Number(event.target.value); requestDraw(); };
  $(".va-reset").onclick = () => { state.R = identity(); state.flip = 1; state.zoom = 1; state.pan = [0, 0]; $(".va-mirror").setAttribute("aria-pressed", "false"); requestDraw(); };

  $$(".va-score-mode button").forEach((button) => (button.onclick = () => {
    state.scoreMode = button.dataset.mode;
    state.goodIndex = -1;
    $$(".va-score-mode button").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
    requestDraw();
  }));
  $(".va-best").onclick = () => {
    const info = scoreInfo();
    if (!info || info.missing) return;
    state.goodIndex = 0;
    lookFrom(info.directions[info.good[0]]);
    status(info.label ? `Direction that best separates the categories of ${info.label}.` : "Best-scoring direction (spin, mirror or level freely: that does not change the score).");
  };
  $(".va-next").onclick = () => {
    const info = scoreInfo();
    if (!info || info.missing) return;
    state.goodIndex = (state.goodIndex + 1) % info.good.length;
    lookFrom(info.directions[info.good[state.goodIndex]]);
    status(`Good view ${state.goodIndex + 1} of ${info.good.length} (at least 25° apart).`);
  };
  let mapDragging = false;
  const mapPick = (event) => {
    const info = scoreInfo();
    if (!info || info.missing) return;
    const { c, r } = mapGeometry();
    const box = mapCanvas.getBoundingClientRect();
    const X = (event.clientX - box.left - c) / r, Y = -(event.clientY - box.top - c) / r;
    const rho2 = X * X + Y * Y;
    if (rho2 > 1) return;
    const z = 1 - rho2, s = Math.sqrt(1 + z);
    lookFrom([X * s, Y * s, z]);
  };
  mapCanvas.addEventListener("pointerdown", (e) => { mapDragging = true; mapCanvas.setPointerCapture(e.pointerId); mapPick(e); });
  mapCanvas.addEventListener("pointermove", (e) => mapDragging && mapPick(e));
  mapCanvas.addEventListener("pointerup", () => (mapDragging = false));

  $(".va-save").textContent = standalone ? "Save view" : "Download view";
  $(".va-save").onclick = () => {
    const view = currentView();
    const blob = new Blob([JSON.stringify(view, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    download(`scexplore3d_view_${state.key}.json`, url);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status(`Saved view JSON. Apply it with scexplore3d.apply_view(adata, "scexplore3d_view_${state.key}.json").`);
  };
  if (!standalone) {
    $(".va-use").hidden = false;
    $(".va-use").onclick = () => {
      model.set("view", currentView());
      model.save_changes();
      status("View sent to Python: widget.view (then widget.apply(adata)).");
    };
  }
  $(".va-load").onclick = () => $(".va-file").click();
  $(".va-file").onchange = async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    try { applyView(JSON.parse(await file.text())); } catch (error) { status("Could not read view: " + error.message); }
    event.target.value = "";
  };
  $(".va-png").onclick = () => { draw(); download(`scexplore3d_${state.key}.png`, glCanvas.toDataURL("image/png")); };

  // ---------- pointer, wheel and keyboard ----------
  let drag = null;
  glCanvas.addEventListener("contextmenu", (e) => e.preventDefault());
  glCanvas.addEventListener("pointerdown", (e) => {
    stage.focus({ preventScroll: true });
    const mode = e.button === 2 || e.ctrlKey || e.metaKey ? "pan" : e.shiftKey ? "roll" : "rotate";
    drag = { mode, x: e.clientX, y: e.clientY };
    glCanvas.setPointerCapture(e.pointerId);
  });
  glCanvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.mode === "rotate") {
      const angle = Math.hypot(dx, dy) * 0.008;
      if (angle > 0) state.R = orthonormalize(matMul(rotation([dy, state.flip * dx, 0], angle), state.R));
    } else if (drag.mode === "roll") {
      state.R = orthonormalize(matMul(rotation([0, 0, 1], -state.flip * dx * 0.01), state.R));
    } else {
      state.pan[0] += (dx * 2) / glCanvas.clientWidth;
      state.pan[1] -= (dy * 2) / glCanvas.clientHeight;
    }
    requestDraw();
  });
  const endDrag = () => (drag = null);
  glCanvas.addEventListener("pointerup", endDrag);
  glCanvas.addEventListener("pointercancel", endDrag);
  glCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const box = glCanvas.getBoundingClientRect();
    const cx = ((e.clientX - box.left) / box.width) * 2 - 1, cy = 1 - ((e.clientY - box.top) / box.height) * 2;
    const factor = Math.exp(-e.deltaY * 0.0015);
    state.zoom *= factor;
    state.pan = [cx - (cx - state.pan[0]) * factor, cy - (cy - state.pan[1]) * factor];
    requestDraw();
  }, { passive: false });
  stage.addEventListener("keydown", (e) => {
    const step = (e.shiftKey ? 15 : 2) * DEG;
    const turns = { ArrowLeft: [0, -state.flip, 0], ArrowRight: [0, state.flip, 0], ArrowUp: [-1, 0, 0], ArrowDown: [1, 0, 0] };
    if (turns[e.key]) state.R = orthonormalize(matMul(rotation(turns[e.key], step), state.R));
    else if (e.key === "q" || e.key === "Q") return roll(step), e.preventDefault();
    else if (e.key === "e" || e.key === "E") return roll(-step), e.preventDefault();
    else if (e.key === "+" || e.key === "=") state.zoom *= 1.1;
    else if (e.key === "-") state.zoom /= 1.1;
    else return;
    e.preventDefault();
    requestDraw();
  });

  // ---------- sizing and start ----------
  const resize = () => {
    const dpr = window.devicePixelRatio || 1;
    for (const canvas of [glCanvas, overlay]) {
      canvas.width = Math.max(1, Math.round(stage.clientWidth * dpr));
      canvas.height = Math.max(1, Math.round(stage.clientHeight * dpr));
    }
    requestDraw();
  };
  // standalone page: the 3D field fills the window height below the toolbars
  const fitPage = () => {
    const top = stage.getBoundingClientRect().top + window.scrollY;
    el.style.setProperty("--va-stage-h", Math.max(420, Math.floor(window.innerHeight - top - 18)) + "px");
  };
  const observer = new ResizeObserver(resize);
  const pageObserver = new ResizeObserver(fitPage);
  if (standalone) { fitPage(); window.addEventListener("resize", fitPage); pageObserver.observe($(".va-toolbar")); }
  observer.observe(stage);
  observer.observe(mapCanvas);

  switchEmbedding(state.key, false);
  uploadColors();
  const initial = (model.get("view") && model.get("view").basis ? model.get("view") : null) || payload.initial_view;
  if (initial && initial.basis) applyView(initial, true);
  resize();

  const onView = () => {
    const view = model.get("view");
    if (view && view.basis) applyView(view, true);
  };
  if (!standalone && model.on) model.on("change:view", onView);
  return () => {
    observer.disconnect();
    if (standalone) window.removeEventListener("resize", fitPage);
    pageObserver.disconnect();
    if (frame !== null) cancelAnimationFrame(frame);
    if (!standalone && model.off) model.off("change:view", onView);
    if (live && model.off) model.off("msg:custom", onMessage);
    const lose = gl.getExtension("WEBGL_lose_context");
    if (lose) lose.loseContext();
  };
}

export default { render };
