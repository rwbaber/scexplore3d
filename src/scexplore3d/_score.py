"""Label-free scoring of viewing directions.

For each candidate direction, the 3D embedding is projected orthographically and
we measure how many of each cell's k nearest neighbours in a *reference* space
(by default the latent representation used to build the embedding) remain among
its k nearest neighbours in 2D. Scores never use cell annotations, so choosing
the best-scoring view is not circular with respect to the labels.

Rotating a projection within the image plane, or mirroring it, does not change
neighbourhoods, so only the viewing direction matters, and opposite directions
are equivalent: directions are sampled on a hemisphere.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ._core import basis_from_direction, get_coordinates, normalize, sha256_array


def hemisphere_directions(n: int) -> np.ndarray:
    """Near-uniform directions on the z >= 0 hemisphere (Fibonacci lattice)."""
    index = np.arange(n) + 0.5
    z = index / n
    radius = np.sqrt(1 - z**2)
    phi = index * np.pi * (3 - np.sqrt(5))
    return np.column_stack([radius * np.cos(phi), radius * np.sin(phi), z])


def _neighbors_2d(points: np.ndarray, k: int) -> np.ndarray:
    return cKDTree(points).query(points, k=k + 1)[1][:, 1:]


def _neighbors_nd(points: np.ndarray, k: int) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors

    return NearestNeighbors(n_neighbors=k + 1).fit(points).kneighbors(points, return_distance=False)[:, 1:]


def _recall(reference: np.ndarray, candidate: np.ndarray) -> float:
    k = reference.shape[1]
    hits = (reference[:, :, None] == candidate[:, None, :]).any(axis=2).sum(axis=1)
    return float(hits.mean() / k)


def default_reference(adata) -> str | None:
    """The representation the neighbour graph was built on, else X_pca, else None."""
    params = adata.uns.get("neighbors", {}).get("params", {}) if "neighbors" in adata.uns else {}
    use_rep = params.get("use_rep")
    if use_rep is not None and use_rep in adata.obsm:
        return str(use_rep)
    if "X_pca" in adata.obsm:
        return "X_pca"
    return None


def score_views(
    adata,
    key: str,
    reference: str | None = "auto",
    *,
    dims=(0, 1, 2),
    n_directions: int = 400,
    n_neighbors: int = 15,
    n_cells: int = 5000,
    compare_2d: bool = True,
    seed: int = 0,
    store: bool = True,
) -> dict:
    """Score viewing directions of a 3D embedding by neighbour preservation.

    Parameters
    ----------
    key
        3D embedding in ``adata.obsm``.
    reference
        ``obsm`` key of the space whose neighbourhoods should be preserved.
        ``"auto"`` uses the representation behind ``adata.uns['neighbors']``,
        then ``X_pca``; ``None`` uses the 3D embedding itself (then scores
        only measure what projection loses).
    n_cells
        Cells subsampled for scoring; neighbours are computed within the subsample.
    compare_2d
        Also score existing 2D embeddings (e.g. a native 2D UMAP) on the same cells.

    Returns
    -------
    dict with ``directions`` (n, 3; toward the viewer), ``values`` (n,),
    ``best_direction``, ``best_value``, ``value_3d`` and ``native_2d`` scores.
    Stored in ``adata.uns['scexplore3d']['scores'][key]`` when ``store``.
    """
    if reference == "auto":
        reference = default_reference(adata)
    coordinates = get_coordinates(adata, key, dims)
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(adata.n_obs, size=min(n_cells, adata.n_obs), replace=False))
    points = normalize(coordinates)[sample]
    if reference is None:
        reference_points = points
    else:
        values = adata.obsm[reference]
        values = values.to_numpy() if hasattr(values, "to_numpy") else np.asarray(values)
        reference_points = np.asarray(values[sample], dtype=np.float64)
    k = min(n_neighbors, len(sample) - 1)
    reference_neighbors = _neighbors_nd(reference_points, k)

    directions = hemisphere_directions(n_directions)
    scores = np.empty(n_directions)
    for index, direction in enumerate(directions):
        projected = points @ basis_from_direction(direction).T
        scores[index] = _recall(reference_neighbors, _neighbors_2d(projected, k))

    native_2d = {}
    if compare_2d:
        for other in adata.obsm.keys():
            shape = getattr(adata.obsm[other], "shape", ())
            if len(shape) == 2 and shape[1] == 2 and not other.endswith("_view"):
                other_values = np.asarray(adata.obsm[other])[sample]
                if np.isfinite(other_values).all():
                    native_2d[str(other)] = _recall(reference_neighbors, _neighbors_2d(other_values, k))

    best = int(np.argmax(scores))
    result = {
        "metric": "knn_recall",
        "embedding_key": key,
        "embedding_sha256": sha256_array(coordinates),
        "dims": [int(d) for d in dims],
        "reference": reference if reference is not None else "self",
        "n_neighbors": int(k),
        "n_cells": int(len(sample)),
        "seed": int(seed),
        "directions": directions,
        "values": scores,
        "best_direction": directions[best],
        "best_value": float(scores[best]),
        "value_3d": _recall(reference_neighbors, _neighbors_nd(points, k)) if reference is not None else 1.0,
        "native_2d": native_2d,
    }
    if store and not getattr(adata, "isbacked", False):
        adata.uns.setdefault("scexplore3d", {}).setdefault("scores", {})[key] = result
    return result


def _separation(neighbors: np.ndarray, codes: np.ndarray) -> float:
    """Share of each cell's neighbours with its label, averaged per label, then over labels."""
    valid = codes >= 0
    same = (codes[neighbors] == codes[:, None]).mean(axis=1)
    sums = np.bincount(codes[valid], weights=same[valid])
    counts = np.bincount(codes[valid], minlength=len(sums))
    present = counts > 0
    return float(np.mean(sums[present] / counts[present])) if present.any() else float("nan")


def label_scores(
    adata,
    key: str,
    labels,
    *,
    dims=(0, 1, 2),
    n_directions: int = 400,
    n_neighbors: int = 15,
    n_cells: int = 5000,
    seed: int = 0,
    store: bool = True,
) -> dict:
    """Score viewing directions by how well the categories of ``obs`` columns are separated.

    For each direction, the score is the share of each cell's ``n_neighbors`` nearest
    neighbours in 2D that have the same label, averaged per label and then over labels.
    Unlike :func:`score_views`, this uses the annotations. Cells, directions and
    settings are the same as in :func:`score_views` with the same arguments.

    Returns ``{column: {"values", "value_3d", "best_direction", "best_value", ...}}``,
    stored in ``adata.uns['scexplore3d']['label_scores'][key]`` when ``store``.
    """
    labels = [labels] if isinstance(labels, str) else list(labels)
    coordinates = get_coordinates(adata, key, dims)
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(adata.n_obs, size=min(n_cells, adata.n_obs), replace=False))
    points = normalize(coordinates)[sample]
    k = min(n_neighbors, len(sample) - 1)
    codes = {c: adata.obs[c].astype("category").cat.codes.to_numpy()[sample] for c in labels}
    directions = hemisphere_directions(n_directions)
    values = {c: np.empty(n_directions) for c in labels}
    for index, direction in enumerate(directions):
        neighbors = _neighbors_2d(points @ basis_from_direction(direction).T, k)
        for c in labels:
            values[c][index] = _separation(neighbors, codes[c])
    neighbors_3d = _neighbors_nd(points, k)
    result = {}
    for c in labels:
        best = int(np.argmax(values[c]))
        result[c] = {
            "metric": "label_separation", "labels": c, "embedding_key": key,
            "embedding_sha256": sha256_array(coordinates), "dims": [int(d) for d in dims],
            "n_neighbors": int(k), "n_cells": int(len(sample)), "seed": int(seed),
            "directions": directions, "values": values[c],
            "best_direction": directions[best], "best_value": float(values[c][best]),
            "value_3d": _separation(neighbors_3d, codes[c]),
        }
    if store and not getattr(adata, "isbacked", False):
        adata.uns.setdefault("scexplore3d", {}).setdefault("label_scores", {}).setdefault(key, {}).update(result)
    return result


def best_view(adata, key: str, scores: dict | None = None, up=(0, 1, 0), labels: str | None = None) -> dict:
    """View record for the best-scoring direction (runs ``score_views`` if needed).

    With ``labels`` (an ``obs`` column), the direction that best separates its
    categories (:func:`label_scores`) instead of the label-free score.
    """
    from ._core import make_view

    if labels is not None and scores is None:
        stored = adata.uns.get("scexplore3d", {}).get("label_scores", {}).get(key, {}).get(labels)
        scores = stored if stored is not None else label_scores(adata, key, labels)[labels]
    if labels is not None:
        view = make_view(adata, key, direction=scores["best_direction"], up=up, dims=scores.get("dims", (0, 1, 2)))
        view["score"] = {"metric": "label_separation", "labels": labels,
                         "value": float(scores["best_value"]), "best_value": float(scores["best_value"])}
        return view
    if scores is None:
        stored = adata.uns.get("scexplore3d", {}).get("scores", {}).get(key)
        scores = stored if stored is not None else score_views(adata, key)
    view = make_view(adata, key, direction=scores["best_direction"], up=up, dims=scores.get("dims", (0, 1, 2)))
    view["score"] = {
        "metric": scores["metric"],
        "value": float(scores["best_value"]),
        "reference": scores["reference"],
        "best_value": float(scores["best_value"]),
    }
    return view


def score_view(adata, view: dict) -> dict:
    """Exact score of one view, on the same cells and settings as the stored direction scores."""
    from ._core import _check_basis

    key = view["embedding_key"]
    stored = adata.uns.get("scexplore3d", {}).get("scores", {}).get(key, {}) if "scexplore3d" in adata.uns else {}
    reference = stored.get("reference", default_reference(adata))
    reference = None if reference == "self" else reference
    n_cells, k, seed = int(stored.get("n_cells", 5000)), int(stored.get("n_neighbors", 15)), int(stored.get("seed", 0))
    coordinates = get_coordinates(adata, key, view.get("dims", (0, 1, 2)))
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(adata.n_obs, size=min(n_cells, adata.n_obs), replace=False))
    points = normalize(coordinates)[sample]
    if reference is None:
        reference_points = points
    else:
        values = adata.obsm[reference]
        reference_points = np.asarray((values.to_numpy() if hasattr(values, "to_numpy") else np.asarray(values))[sample], dtype=np.float64)
    k = min(k, len(sample) - 1)
    reference_neighbors = _neighbors_nd(reference_points, k)
    projected = points @ _check_basis(view["basis"]).T
    return {
        "metric": "knn_recall",
        "value": _recall(reference_neighbors, _neighbors_2d(projected, k)),
        "reference": reference if reference is not None else "self",
        "n_neighbors": k,
        "n_cells": int(len(sample)),
    }
