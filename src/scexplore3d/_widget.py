"""Jupyter widget (anywidget): rotate in the notebook, get the view back in Python."""

from __future__ import annotations

from pathlib import Path

from ._core import apply_view
from ._genes import GeneSource
from ._payload import build_payload, display_sample

STATIC = Path(__file__).parent / "static"

try:
    import anywidget
    import traitlets
except ImportError:  # pragma: no cover - optional dependency
    anywidget = None


if anywidget is not None:

    class ViewWidget(anywidget.AnyWidget):
        """Interactive viewer. Click **Use in Python** and read ``widget.view``.

        Setting ``widget.view`` from Python (e.g. to ``scexplore3d.best_view(...)``
        or a loaded JSON record) moves the camera.
        """

        _esm = STATIC / "viewer.js"
        _css = STATIC / "viewer.css"
        data = traitlets.Dict().tag(sync=True)
        view = traitlets.Dict().tag(sync=True)
        height = traitlets.Int(620).tag(sync=True)
        standalone = traitlets.Bool(False).tag(sync=True)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._source = None
            self.on_msg(self._on_message)

        def _connect(self, source):
            """Let the viewer look up genes and signature scores (a :class:`GeneSource`)."""
            self._source = source

        def _on_message(self, _widget, content, _buffers):
            if isinstance(content, dict) and content.get("type") == "genes":
                if self._source is None:
                    self.send({"type": "error", "message": "this widget is not connected to an AnnData object"})
                else:
                    self.send(self._source.respond(content))

        def apply(self, adata, key_added: str | None = None, **kwargs):
            """Add the chosen 2D projection to ``adata.obsm`` (see :func:`scexplore3d.apply_view`)."""
            if not self.view:
                raise ValueError("No view chosen yet: rotate, then click 'Use in Python'.")
            return apply_view(adata, dict(self.view), key_added, **kwargs)

else:
    ViewWidget = None


def show(
    adata,
    keys=None,
    color=None,
    *,
    scores: bool | str = "auto",
    reference: str | None = "auto",
    layer: str | None = None,
    use_raw: bool = False,
    max_cells: int | None = None,
    view: dict | None = None,
    height: int = 620,
    score_kwargs: dict | None = None,
):
    """Open the viewer as a Jupyter widget (requires ``pip install 'scexplore3d[widget]'``).

    Arguments are as for :func:`scexplore3d.write_html`. Returns the widget; after
    clicking **Use in Python**, call ``widget.apply(adata)``. Gene search reads any
    gene from ``adata`` (``X``, ``layer`` or ``raw``); signature scores use
    ``sc.tl.score_genes``.
    """
    if ViewWidget is None:
        raise ImportError(
            "The widget needs anywidget: pip install 'scexplore3d[widget]'. "
            "Alternatively use scexplore3d.write_html(adata, 'viewer.html')."
        )
    payload = build_payload(
        adata, keys, color, scores=scores, reference=reference, layer=layer, use_raw=use_raw,
        max_cells=max_cells, initial_view=view, score_kwargs=score_kwargs,
    )
    source = GeneSource(adata, layer, use_raw, display_sample(adata.n_obs, max_cells))
    payload["gene_names"] = source.gene_names()
    widget = ViewWidget(data=payload, view=view or {}, height=height)
    widget._connect(source)
    return widget
