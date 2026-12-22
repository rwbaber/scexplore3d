"""Live gene lookup and signature scores for the widget and the local server."""

from __future__ import annotations

import threading

import numpy as np

from ._payload import continuous_entry, expression_source, resolve_genes


class GeneSource:
    """Answers viewer requests ``{"type": "genes", "genes": [...]}`` from an AnnData object.

    One gene gives its expression; several genes give a signature score computed
    with ``sc.tl.score_genes``. Values come from ``X``, ``layer`` or ``raw``.
    """

    def __init__(self, adata, layer=None, use_raw=False, sample=None):
        self.adata, self.layer, self.use_raw, self.sample = adata, layer, use_raw, sample
        self._lock = threading.Lock()  # score_genes writes a temporary obs column

    def gene_names(self) -> list[str]:
        return [str(g) for g in expression_source(self.adata, self.layer, self.use_raw)[0]]

    def respond(self, content) -> dict:
        """Reply message for the viewer: a colour entry or an error."""
        if not isinstance(content, dict) or content.get("type") != "genes":
            return {"type": "error", "message": "unknown request"}
        try:
            entry, note = self.entry([str(g) for g in content.get("genes", [])])
            return {"type": "color", "entry": entry, "note": note}
        except Exception as error:  # report to the viewer instead of failing silently
            return {"type": "error", "message": str(error)}

    def entry(self, genes: list[str]) -> tuple[dict, str]:
        adata, layer, use_raw = self.adata, self.layer, self.use_raw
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
            with self._lock:
                sc.tl.score_genes(adata, found, score_name=column, use_raw=bool(use_raw and adata.raw is not None),
                                  layer=None if use_raw else layer, random_state=0)
                values = adata.obs.pop(column).to_numpy(dtype=np.float64)
            name = "score: " + "+".join(found) if len(found) <= 4 else f"score: {'+'.join(found[:3])}+{len(found) - 3} more"
            note = f"Signature score of {len(found)} genes, computed with sc.tl.score_genes{note}"
        entry = continuous_entry(name, values if self.sample is None else values[self.sample])
        if entry is None:
            raise ValueError("no finite values")
        entry["genes"] = found
        return entry, note
