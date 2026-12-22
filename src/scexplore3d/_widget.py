"""Jupyter widget (anywidget): rotate in the notebook, get the view back in Python."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ._core import apply_view
from ._payload import build_payload, continuous_entry, display_sample, expression_source, resolve_genes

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

        def _connect(self, adata, layer, use_raw, sample):
            """Let the viewer look up genes and signature scores in ``adata``."""
            self._source = (adata, layer, use_raw, sample)

        def _on_message(self, _widget, content, _buffers):
            if not isinstance(content, dict) or content.get("type") != "genes":
                return
            try:
                entry, note = self._gene_entry([str(g) for g in content.get("genes", [])])
                self.send({"type": "color", "entry": entry, "note": note})
            except Exception as error:  # report to the viewer instead of failing silently
                self.send({"type": "error", "message": str(error)})

        def _gene_entry(self, genes):
            if self._source is None:
                raise ValueError("this widget is not connected to an AnnData object")
            adata, layer, use_raw, sample = self._source
            names, matrix = expression_source(adata, layer, use_raw)
            found, missing = resolve_genes(names, genes)
            if not found:
                raise ValueError(f"not found: {', '.join(missing)}")
            note = f" (not found: {', '.join(missing)})" if missing else ""
            if len(found) == 1:
                column = matrix[:, names.get_loc(found[0])]
                values = np.asarray(column.toarray() if hasattr(column, "toarray") else column, dtype=np.float64).ravel()
                name = found[0]
                note = f"Expression{note}"
            else:
                import scanpy as sc

                column = "_scexplore3d_score"
                sc.tl.score_genes(adata, found, score_name=column, use_raw=bool(use_raw and adata.raw is not None),
                                  layer=None if use_raw else layer, random_state=0)
                values = adata.obs.pop(column).to_numpy(dtype=np.float64)
                name = "score: " + "+".join(found) if len(found) <= 4 else f"score: {'+'.join(found[:3])}+{len(found) - 3} more"
                note = f"Signature score of {len(found)} genes, computed with sc.tl.score_genes{note}"
            entry = continuous_entry(name, values if sample is None else values[sample])
            if entry is None:
                raise ValueError("no finite values")
            entry["genes"] = found
            return entry, note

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
    payload["gene_names"] = [str(g) for g in expression_source(adata, layer, use_raw)[0]]
    widget = ViewWidget(data=payload, view=view or {}, height=height)
    widget._connect(adata, layer, use_raw, display_sample(adata.n_obs, max_cells))
    return widget
