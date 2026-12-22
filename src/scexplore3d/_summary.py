"""Plain-text summary of chosen views (printed, not written to a file)."""

from __future__ import annotations

import numpy as np

from ._core import check_view
from ._score import score_view


def _format_params(record: dict) -> str:
    skip = {"method", "package", "use_rep"}
    params = {k.removeprefix("param_"): v for k, v in record.items() if k not in skip}
    return ", ".join(f"{k}={v}" for k, v in params.items()) if params else "defaults"


def summary(adata, view_key: str | None = None) -> None:
    """Print what was chosen for each applied view (or only ``view_key``).

    Shows the embedding method and parameters, the exact label-free score of the
    chosen view next to the best sampled view, the 3D embedding itself and any
    native 2D embedding, and whether the view still matches the data.
    """
    record = adata.uns.get("scexplore3d", {}) if "scexplore3d" in adata.uns else {}
    views = dict(record.get("views", {}))
    if view_key is not None:
        if view_key not in views:
            raise KeyError(f"{view_key!r} is not an applied view; applied: {list(views)}")
        views = {view_key: views[view_key]}
    if not views:
        print("No views applied yet. Use scexplore3d.apply_view(adata, view) first.")
        return
    for name, view in views.items():
        key = view["embedding_key"]
        embedding = dict(record.get("embeddings", {}).get(key, {}))
        scores = record.get("scores", {}).get(key)
        lines = [f"View {name!r}  (adata.obsm[{name!r}], {adata.n_obs:,} cells)"]
        if embedding:
            lines.append(f"  embedding     {key}: {embedding.get('method', '?')} on {embedding.get('use_rep', '?')}"
                         f" ({embedding.get('package', 'version unknown')})")
            lines.append(f"  parameters    {_format_params(embedding)}")
        else:
            lines.append(f"  embedding     {key} (computed outside scexplore3d; method not recorded)")
        mirrored = bool(view.get("mirrored", False))
        lines.append(f"  view          chosen {view.get('created', '?')}, mirrored: {'yes' if mirrored else 'no'}, "
                     f"direction {(np.round(np.asarray(view.get('view_direction', [np.nan] * 3), float), 3) + 0.0).tolist()}")
        if scores is not None:
            exact = score_view(adata, view)
            values = np.asarray(scores["values"], dtype=float)
            better = int((values > exact["value"]).sum())
            lines.append(f"  score         {exact['value']:.3f} chosen view | {values.max():.3f} best, "
                         f"{np.median(values):.3f} median of {len(values)} directions "
                         f"({better} directions score higher)")
            native = ", ".join(f"{k} {float(v):.3f}" for k, v in dict(scores.get("native_2d", {})).items())
            lines.append(f"                {float(scores['value_3d']):.3f} 3D embedding itself"
                         + (f" | native 2D: {native}" if native else ""))
            lines.append(f"                = fraction of each cell's {exact['n_neighbors']} nearest neighbours in "
                         f"{exact['reference']} kept in 2D ({exact['n_cells']:,} sampled cells; label-free)")
        else:
            lines.append(f"  score         not computed (run scexplore3d.score_views(adata, {key!r}))")
        problems = check_view(adata, view)
        lines.append("  data check    OK: cells and coordinates match the view record" if not problems
                     else "  data check    MISMATCH: " + "; ".join(problems))
        print("\n".join(lines) + "\n")
