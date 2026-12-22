"""Local server: the viewer in a browser, with live access to every gene."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ._genes import GeneSource
from ._html import viewer_html
from ._payload import build_payload, display_sample


def _handler(page: bytes, source: GeneSource):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 (http.server API)
            if self.path in ("/", "/index.html"):
                self._reply(page, "text/html; charset=utf-8")
            else:
                self._reply(b"not found", "text/plain", 404)

        def do_POST(self):  # noqa: N802
            if self.path != "/genes":
                self._reply(b"not found", "text/plain", 404)
                return
            try:
                content = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                content = None
            message = source.respond(content)
            self._reply(json.dumps(message).encode(), "application/json")

        def log_message(self, *args):  # keep the terminal quiet
            pass

    return Handler


def serve(
    adata,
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
    port: int = 8765,
    open_browser: bool = True,
    block: bool = True,
):
    """Open the viewer in a browser, served from this computer, with every gene available.

    Gene search and signature scores (``sc.tl.score_genes``) are computed in Python
    on request, as in the Jupyter widget, so no genes are stored in the page. The
    server listens on 127.0.0.1 only. Arguments are as for :func:`scexplore3d.write_html`.

    With ``block=True`` (default) it runs until interrupted (Ctrl+C). With
    ``block=False`` it runs in a background thread and the server is returned;
    call ``server.shutdown()`` to stop it.
    """
    payload = build_payload(
        adata, keys, color, scores=scores, reference=reference, layer=layer, use_raw=use_raw,
        max_cells=max_cells, initial_view=initial_view, title=title, score_kwargs=score_kwargs,
    )
    source = GeneSource(adata, layer, use_raw, display_sample(adata.n_obs, max_cells))
    payload["gene_names"] = source.gene_names()
    page = viewer_html(payload, description, live=True).encode("utf-8")
    handler = _handler(page, source)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError:  # port in use: take any free port
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"scexplore3d: serving {adata.n_obs:,} cells at {url}" + ("  (Ctrl+C to stop)" if block else ""))
    if open_browser:
        webbrowser.open(url)
    if not block:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("scexplore3d: stopped")
    finally:
        server.server_close()
    return None
