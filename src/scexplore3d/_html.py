"""Standalone, offline HTML viewer (no server, no CDN)."""

from __future__ import annotations

import html
import json
from pathlib import Path

from ._payload import build_payload

STATIC = Path(__file__).parent / "static"

PAGE_CSS = """
:root { color-scheme: light; }
body { margin: 0; padding: 14px 18px 18px; background: #fafbfc; color: #24333f;
       font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
header h1 { font-size: 20px; margin: 0 0 4px; }
header p { margin: 0; color: #5d6b77; font-size: 13px; }
#app { background: transparent; }
@media (max-width: 820px) { body { padding: 12px 16px; } }
"""

INTRO = (
    "Rotate the 3D embedding and colour it by annotations, genes or gene signatures. "
    "<b>Save view</b> downloads the current view as a small JSON file; "
    "<code>scexplore3d.apply_view(adata, 'view.json')</code> gives the 2D coordinates of every cell."
)


def viewer_html(payload: dict, description: str | None = None) -> str:
    """Render a payload (see :func:`scexplore3d.build_payload`) to an HTML string."""
    script = (STATIC / "viewer.js").read_text()
    script = script.replace("export default { render };", "")
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    title = html.escape(payload.get("title") or "scexplore3d")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{PAGE_CSS}
{(STATIC / "viewer.css").read_text()}</style>
</head>
<body>
<header><h1>{title}</h1><p>{INTRO}</p>{f"<p>{description}</p>" if description else ""}</header>
<div id="app"></div>
<script type="application/json" id="va-data">{data}</script>
<script type="module">
{script}
const state = {{ data: JSON.parse(document.getElementById("va-data").textContent), standalone: true, view: {{}} }};
const model = {{
  get: (name) => state[name],
  set: (name, value) => {{ state[name] = value; }},
  save_changes() {{}}, on() {{}}, off() {{}},
}};
render({{ model, el: document.getElementById("app") }});
</script>
</body>
</html>
"""


def write_html(
    adata,
    path: str | Path,
    keys=None,
    color=None,
    *,
    scores: bool | str = "auto",
    reference: str | None = "auto",
    layer: str | None = None,
    use_raw: bool = False,
    max_cells: int | None = None,
    initial_view: dict | None = None,
    title: str | None = None,
    description: str | None = None,
    score_kwargs: dict | None = None,
    genes: str | list | None = "auto",
) -> Path:
    """Write a self-contained HTML viewer for the 3D embeddings in ``adata``.

    Parameters
    ----------
    keys
        ``obsm`` keys to include (default: all with >= 3 columns).
    color
        ``obs`` columns and/or gene names to colour by (default: categorical ``obs`` columns).
    scores
        ``True`` computes label-free view scores (a few seconds per embedding),
        ``"auto"`` reuses scores already stored by :func:`scexplore3d.score_views`.
    max_cells
        Show a random subset of cells for very large data. Saved views still apply
        to all cells, because the projection is linear.
    description
        Extra text (HTML allowed) shown under the title, e.g. the data source.
    genes
        Genes stored in the file for gene search and signature scores. ``"auto"``
        stores all genes if there are at most 3,000, else the highly variable genes
        (``adata.var['highly_variable']``); ``"all"``, a list of names, or ``None``.
        Values come from ``X``, ``layer`` or ``raw`` as they are (use log-normalised
        data) and are stored with 256 levels per gene.
    """
    payload = build_payload(
        adata, keys, color, scores=scores, reference=reference, layer=layer, use_raw=use_raw,
        max_cells=max_cells, initial_view=initial_view, title=title, score_kwargs=score_kwargs, genes=genes,
    )
    path = Path(path)
    path.write_text(viewer_html(payload, description), encoding="utf-8")
    return path
