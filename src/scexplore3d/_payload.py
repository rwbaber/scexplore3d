"""Compact viewer payload shared by the standalone HTML and the Jupyter widget."""

from __future__ import annotations

import base64
import gzip
import warnings
from typing import Sequence

import numpy as np
import pandas as pd

from ._core import find_embeddings, get_coordinates, normalization, sha256_array, sha256_cell_ids

# scanpy's default_20 palette
DEFAULT_20 = [
    "#1f77b4", "#ff7f0e", "#279e68", "#d62728", "#aa40fc", "#8c564b", "#e377c2",
    "#b5bd61", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#dbdb8d", "#9edae5", "#ad494a", "#8c6d31",
]
MAX_CATEGORIES = 200
MAX_HVG = 2000


def _b64(values: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(values).tobytes()).decode("ascii")


def _palette(n: int) -> list[str]:
    if n <= len(DEFAULT_20):
        return DEFAULT_20[:n]
    try:
        from scanpy.plotting.palettes import default_102

        if n <= len(default_102):
            return list(default_102[:n])
    except ImportError:
        pass
    import colorsys

    return [
        "#%02x%02x%02x" % tuple(int(c * 255) for c in colorsys.hls_to_rgb((i * 0.618034) % 1, 0.5, 0.65))
        for i in range(n)
    ]


def _is_categorical(series: pd.Series) -> bool:
    if isinstance(series.dtype, pd.CategoricalDtype) or series.dtype == bool:
        return True
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        return series.nunique(dropna=True) <= MAX_CATEGORIES
    return False


def default_colors(adata) -> list[str]:
    """Categorical ``obs`` columns with 2..MAX_CATEGORIES levels."""
    columns = []
    for column in adata.obs.columns:
        series = adata.obs[column]
        if _is_categorical(series) and 2 <= series.nunique(dropna=True) <= MAX_CATEGORIES:
            columns.append(str(column))
    return columns


def expression_source(adata, layer: str | None, use_raw: bool):
    """Gene names and matrix that gene colours and scores read from."""
    if use_raw and adata.raw is not None:
        return adata.raw.var_names, adata.raw.X
    if layer is not None:
        return adata.var_names, adata.layers[layer]
    return adata.var_names, adata.X


def resolve_genes(names: pd.Index, genes: Sequence[str]) -> tuple[list[str], list[str]]:
    """Match gene names exactly, else case-insensitively. Returns (found, missing)."""
    lower = {}
    for name in names:
        lower.setdefault(str(name).lower(), str(name))
    found, missing = [], []
    for gene in genes:
        match = gene if gene in names else lower.get(str(gene).lower())
        (found if match is not None else missing).append(match if match is not None else gene)
    return list(dict.fromkeys(found)), missing


def display_sample(n_obs: int, max_cells: int | None, seed: int = 0) -> np.ndarray | None:
    """Indices of the displayed cells, or None for all cells."""
    if max_cells is None or n_obs <= max_cells:
        return None
    return np.sort(np.random.default_rng(seed).choice(n_obs, size=max_cells, replace=False))


def _gene_values(adata, gene: str, layer: str | None, use_raw: bool) -> np.ndarray:
    names, matrix = expression_source(adata, layer, use_raw)
    column = matrix[:, names.get_loc(gene)]
    if hasattr(column, "toarray"):
        column = column.toarray()
    return np.asarray(column, dtype=np.float64).ravel()


def _color_entry(adata, name: str, sample: np.ndarray | None, layer, use_raw) -> dict | None:
    if name in adata.obs.columns:
        series = adata.obs[name]
        if _is_categorical(series):
            series = series.astype("category")
            categories = [str(c) for c in series.cat.categories]
            if len(categories) > MAX_CATEGORIES:
                warnings.warn(f"skipping {name!r}: {len(categories)} categories", stacklevel=3)
                return None
            stored = adata.uns.get(f"{name}_colors") if f"{name}_colors" in adata.uns else None
            palette = [str(c) for c in stored] if stored is not None and len(stored) == len(categories) else _palette(len(categories))
            codes = series.cat.codes.to_numpy().astype(np.int16)
            codes = codes if sample is None else codes[sample]
            return {"name": name, "kind": "categorical", "categories": categories, "palette": palette, "codes": _b64(codes.astype("<i2"))}
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        label = name
    else:
        var_names = adata.raw.var_names if use_raw and adata.raw is not None else adata.var_names
        if name not in var_names:
            warnings.warn(f"skipping {name!r}: neither an obs column nor a gene", stacklevel=3)
            return None
        values = _gene_values(adata, name, layer, use_raw)
        label = name + (f" ({layer})" if layer else "")
    entry = continuous_entry(label, values if sample is None else values[sample])
    if entry is not None:
        entry["gene"] = True
    return entry


def continuous_entry(label: str, values: np.ndarray) -> dict | None:
    """Colour entry for numeric values: uint8 codes between the minimum and the 99.5th percentile."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return None
    vmin = float(np.min(values[finite]))
    vmax = float(np.percentile(values[finite], 99.5))
    if vmax <= vmin:
        vmax = float(np.max(values[finite]))
    span = vmax - vmin if vmax > vmin else 1.0
    encoded = np.full(values.shape, 255, dtype=np.uint8)
    encoded[finite] = np.round(np.clip((values[finite] - vmin) / span, 0, 1) * 254).astype(np.uint8)
    return {"name": label, "kind": "continuous", "vmin": vmin, "vmax": vmax, "values": _b64(encoded)}


def _choose_genes(adata, genes, names: pd.Index, colors: list[str]) -> list[str]:
    if genes is None or genes is False:
        return []  # genes named in `color` are shown as ready-made colours
    if isinstance(genes, str) and genes == "all":
        chosen = [str(g) for g in names]
    elif isinstance(genes, str) and genes == "hvg":
        if "highly_variable" not in adata.var.columns:
            raise ValueError("genes='hvg' needs adata.var['highly_variable'] (sc.pp.highly_variable_genes)")
        var = adata.var[adata.var["highly_variable"].to_numpy(dtype=bool)]
        if len(var) > MAX_HVG:  # keep the most variable genes
            if "highly_variable_rank" in var.columns:
                var = var.sort_values("highly_variable_rank")
            elif "dispersions_norm" in var.columns:
                var = var.sort_values("dispersions_norm", ascending=False)
            var = var.iloc[:MAX_HVG]
        chosen = [str(g) for g in var.index]
    else:
        chosen = [genes] if isinstance(genes, str) else [str(g) for g in genes]
    chosen += [c for c in colors if c not in adata.obs.columns]
    found, missing = resolve_genes(names, chosen)
    if missing:
        warnings.warn(f"genes not found: {', '.join(missing[:10])}", stacklevel=3)
    return found


def _expression_entry(matrix, names: pd.Index, genes: list[str], sample: np.ndarray | None) -> dict:
    """Genes x cells as uint8 (per gene between its minimum and maximum), gzip-compressed."""
    columns = matrix[:, names.get_indexer(genes)]
    if sample is not None:
        columns = columns[sample]
    if hasattr(columns, "tocsc"):
        columns = columns.tocsc()
    n_cells = columns.shape[0]
    codes = np.empty((len(genes), n_cells), dtype=np.uint8)
    vmin, vmax = np.zeros(len(genes)), np.zeros(len(genes))
    for start in range(0, len(genes), 256):
        block = columns[:, start:start + 256]
        block = np.asarray(block.toarray() if hasattr(block, "toarray") else block, dtype=np.float64)
        block = np.nan_to_num(block)
        low, high = block.min(axis=0), block.max(axis=0)
        span = np.where(high > low, high - low, 1.0)
        codes[start:start + block.shape[1]] = np.round((block - low) / span * 255).T.astype(np.uint8)
        vmin[start:start + block.shape[1]], vmax[start:start + block.shape[1]] = low, high
    return {
        "genes": genes,
        "vmin": vmin.tolist(),
        "vmax": vmax.tolist(),
        "encoding": "gzip-uint8",
        "data": base64.b64encode(gzip.compress(codes.tobytes(), compresslevel=9, mtime=0)).decode("ascii"),
    }


def _scores_entry(scores: dict) -> dict:
    return {
        "metric": scores["metric"],
        "reference": scores["reference"],
        "n_neighbors": int(scores["n_neighbors"]),
        "n_cells": int(scores["n_cells"]),
        "directions": np.round(np.asarray(scores["directions"], dtype=float), 5).ravel().tolist(),
        "values": np.round(np.asarray(scores["values"], dtype=float), 5).tolist(),
        "value_3d": float(scores["value_3d"]),
        "native_2d": {str(k): float(v) for k, v in dict(scores.get("native_2d", {})).items()},
    }


def build_payload(
    adata,
    keys: Sequence[str] | str | None = None,
    color: Sequence[str] | str | None = None,
    *,
    scores: bool | str = "auto",
    reference: str | None = "auto",
    layer: str | None = None,
    use_raw: bool = False,
    max_cells: int | None = None,
    initial_view: dict | None = None,
    title: str | None = None,
    seed: int = 0,
    score_kwargs: dict | None = None,
    genes: str | Sequence[str] | None = None,
) -> dict:
    """Assemble everything the viewer needs.

    ``scores``: ``True`` computes label-free view scores, ``"auto"`` reuses scores
    stored by :func:`scexplore3d.score_views` (when they match the embedding),
    ``False`` shows none.

    ``genes``: genes stored for search and signature scores in the viewer:
    ``None`` (none), a list of names, ``"hvg"`` (highly variable genes, at most
    2,000) or ``"all"``. Genes named in ``color`` appear in the gene box, not in
    the colour menu.
    """
    from . import __version__
    from ._score import label_scores, score_views

    keys = find_embeddings(adata) if keys is None else ([keys] if isinstance(keys, str) else list(keys))
    if not keys:
        raise ValueError(
            "No embedding with >= 3 columns in adata.obsm. Compute one first, e.g. "
            "scexplore3d.embed_3d(adata, 'umap') or sc.tl.umap(..., n_components=3)."
        )
    colors = default_colors(adata) if color is None else ([color] if isinstance(color, str) else list(color))

    sample = display_sample(adata.n_obs, max_cells, seed)

    embeddings = {}
    score_payload = {}
    stored_scores = adata.uns.get("scexplore3d", {}).get("scores", {}) if "scexplore3d" in adata.uns else {}
    for key in keys:
        coordinates = get_coordinates(adata, key)
        center, scale = normalization(coordinates)
        digest = sha256_array(coordinates)
        shown = (coordinates if sample is None else coordinates[sample]) - center
        embeddings[key] = {
            "data": _b64((shown / scale).astype("<f4")),
            "center": center.tolist(),
            "scale": scale,
            "sha256": digest,
            "n_dims": int(adata.obsm[key].shape[1]),
        }
        result = None
        if scores is True:
            result = score_views(adata, key, reference, **(score_kwargs or {}))
        elif scores == "auto" and key in stored_scores:
            stored = stored_scores[key]
            if stored.get("embedding_sha256") == digest:
                result = stored
        if result is not None:
            score_payload[key] = _scores_entry(result)
            label_columns = [c for c in colors if c in adata.obs.columns and _is_categorical(adata.obs[c])]
            if label_columns:
                separation = label_scores(
                    adata, key, label_columns, dims=result.get("dims", (0, 1, 2)),
                    n_directions=len(result["values"]), n_neighbors=int(result["n_neighbors"]),
                    n_cells=int(result["n_cells"]), seed=int(result.get("seed", 0)), store=False,
                )
                score_payload[key]["labels"] = {
                    c: {"values": np.round(r["values"], 5).tolist(), "value_3d": r["value_3d"]} for c, r in separation.items()
                }

    color_entries = [entry for name in colors if (entry := _color_entry(adata, name, sample, layer, use_raw))]
    color_entries.sort(key=lambda entry: bool(entry.get("gene")))  # annotations first, then genes
    names, matrix = expression_source(adata, layer, use_raw)
    chosen = _choose_genes(adata, genes, names, colors)
    expression = _expression_entry(matrix, names, chosen, sample) if chosen else None
    return {
        "scexplore3d_version": __version__,
        "title": title or "scExplore3D",
        "n_cells": int(adata.n_obs),
        "n_display": int(adata.n_obs if sample is None else len(sample)),
        "cell_ids_sha256": sha256_cell_ids(adata),
        "embeddings": embeddings,
        "colors": color_entries,
        "scores": score_payload,
        "initial_view": initial_view or {},
        "expression": expression,
    }
