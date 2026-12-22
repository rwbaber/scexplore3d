"""Core maths: normalisation, orthographic projection and view records.

A *view* is a plain JSON-serialisable dict. Its ``basis`` holds two orthonormal
row vectors; the 2D coordinates of a cell are

    ((x - center) / scale) @ basis.T

where ``center`` is the bounding-box centre and ``scale`` the largest half-range
of the chosen three embedding dimensions (a translation plus a uniform scale,
so shapes and angles are unchanged). Everything needed to reproduce a view is
stored in the record, and no cells or labels are altered.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA = "scexplore3d.view/1"


def _version() -> str:
    from . import __version__

    return __version__


def find_embeddings(adata, min_dims: int = 3) -> list[str]:
    """Return ``obsm`` keys with at least ``min_dims`` columns (exactly-3D ones first)."""
    keys = []
    for key in adata.obsm.keys():
        shape = getattr(adata.obsm[key], "shape", ())
        if len(shape) == 2 and shape[1] >= min_dims:
            keys.append(key)
    return sorted(keys, key=lambda k: (adata.obsm[k].shape[1] != 3, k))


def get_coordinates(adata, key: str, dims: Sequence[int] = (0, 1, 2)) -> np.ndarray:
    """Three selected embedding columns as a float64 array."""
    if key not in adata.obsm:
        raise KeyError(f"{key!r} not in adata.obsm; available: {list(adata.obsm.keys())}")
    values = adata.obsm[key]
    values = values.to_numpy() if hasattr(values, "to_numpy") else np.asarray(values)
    dims = list(dims)
    if len(dims) != 3:
        raise ValueError("dims must name exactly three embedding columns")
    if values.ndim != 2 or values.shape[1] <= max(dims):
        raise ValueError(f"{key!r} has shape {values.shape}; cannot take columns {dims}")
    coordinates = np.asarray(values[:, dims], dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{key!r} contains non-finite values")
    return coordinates


def normalization(coordinates: np.ndarray) -> tuple[np.ndarray, float]:
    """Bounding-box centre and uniform scale mapping the cloud into [-1, 1]^3."""
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    center = (low + high) / 2
    scale = float(np.max(high - low) / 2)
    if scale <= 0:
        raise ValueError("embedding has zero extent")
    return center, scale


def normalize(coordinates: np.ndarray) -> np.ndarray:
    center, scale = normalization(coordinates)
    return (coordinates - center) / scale


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f4").tobytes()).hexdigest()


def sha256_cell_ids(adata) -> str:
    return hashlib.sha256("\n".join(map(str, adata.obs_names)).encode()).hexdigest()


def basis_from_direction(direction: Sequence[float], up: Sequence[float] = (0, 1, 0)) -> np.ndarray:
    """Orthonormal 2x3 basis for looking *from* ``direction`` toward the origin.

    Row 0 is screen-right, row 1 screen-up (as close to ``up`` as possible).
    """
    toward_viewer = np.asarray(direction, dtype=float)
    toward_viewer /= np.linalg.norm(toward_viewer)
    up = np.asarray(up, dtype=float)
    vertical = up - (up @ toward_viewer) * toward_viewer
    if np.linalg.norm(vertical) < 1e-8:
        fallback = np.array([0.0, 0.0, 1.0]) if abs(toward_viewer[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        vertical = fallback - (fallback @ toward_viewer) * toward_viewer
    vertical /= np.linalg.norm(vertical)
    right = np.cross(vertical, toward_viewer)
    return np.stack([right, vertical])


def _check_basis(basis) -> np.ndarray:
    basis = np.asarray(basis, dtype=np.float64)
    if basis.shape != (2, 3) or not np.isfinite(basis).all():
        raise ValueError("view basis must be a finite 2x3 matrix")
    if not np.allclose(basis @ basis.T, np.eye(2), atol=1e-6):
        raise ValueError("view basis rows are not orthonormal")
    return basis


def project(coordinates: np.ndarray, view: dict) -> np.ndarray:
    """Project raw 3D coordinates with a view (normalisation recomputed from the data)."""
    basis = _check_basis(view["basis"])
    center, scale = normalization(np.asarray(coordinates, dtype=np.float64))
    return ((coordinates - center) / scale) @ basis.T


def make_view(
    adata,
    key: str,
    basis=None,
    *,
    direction: Sequence[float] | None = None,
    up: Sequence[float] = (0, 1, 0),
    dims: Sequence[int] = (0, 1, 2),
) -> dict:
    """Build a view record in Python (e.g. from a best-scoring direction)."""
    if basis is None:
        if direction is None:
            raise ValueError("give basis or direction")
        basis = basis_from_direction(direction, up)
    basis = _check_basis(basis)
    coordinates = get_coordinates(adata, key, dims)
    center, scale = normalization(coordinates)
    return {
        "schema": SCHEMA,
        "scexplore3d_version": _version(),
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "embedding_key": key,
        "dims": [int(d) for d in dims],
        "n_cells": int(adata.n_obs),
        "cell_ids_sha256": sha256_cell_ids(adata),
        "embedding_sha256": sha256_array(coordinates),
        "normalization": {"center": center.tolist(), "scale": scale},
        "basis": basis.tolist(),
        "view_direction": np.cross(basis[0], basis[1]).tolist(),
    }


def load_view(path: str | Path) -> dict:
    view = json.loads(Path(path).read_text())
    if view.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} record")
    return view


def save_view(view: dict, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(view, indent=2) + "\n")
    return path


def _uns_safe(value: Any) -> Any:
    """Drop None values so the record can be written to H5AD."""
    if isinstance(value, dict):
        return {str(k): _uns_safe(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_uns_safe(v) for v in value]
    return value


def check_view(adata, view: dict) -> list[str]:
    """Return a list of mismatches between a view record and ``adata``."""
    problems = []
    if view.get("schema") != SCHEMA:
        problems.append(f"schema is {view.get('schema')!r}, expected {SCHEMA!r}")
    key = view.get("embedding_key")
    if key not in adata.obsm:
        return problems + [f"embedding {key!r} not in adata.obsm"]
    if view.get("n_cells") != adata.n_obs:
        problems.append(f"view has {view.get('n_cells')} cells, adata has {adata.n_obs}")
    elif view.get("cell_ids_sha256") and view["cell_ids_sha256"] != sha256_cell_ids(adata):
        problems.append("cell IDs (or their order) differ from those the view was chosen on")
    coordinates = get_coordinates(adata, key, view.get("dims", (0, 1, 2)))
    if view.get("embedding_sha256") and view["embedding_sha256"] != sha256_array(coordinates):
        problems.append(f"{key!r} coordinates differ from those the view was chosen on")
    return problems


def apply_view(
    adata,
    view: dict | str | Path,
    key_added: str | None = None,
    *,
    strict: bool = True,
    copy: bool = False,
):
    """Add the 2D projection of a saved view to ``adata.obsm``.

    Parameters
    ----------
    view
        A view dict (from the viewer or widget) or a path to its JSON file.
    key_added
        ``obsm`` key for the 2D coordinates; defaults to ``"<embedding_key>_view"``.
        Plot with e.g. ``sc.pl.embedding(adata, basis=key_added, color=...)``.
    strict
        Raise if cell IDs or embedding coordinates differ from those the view was
        chosen on (otherwise only warn).
    """
    import warnings

    if not isinstance(view, dict):
        view = load_view(view)
    problems = check_view(adata, view)
    if problems:
        message = "View does not match this AnnData:\n  - " + "\n  - ".join(problems)
        if strict or view.get("embedding_key") not in adata.obsm:
            raise ValueError(message + "\nPass strict=False to project anyway.")
        warnings.warn(message, stacklevel=2)
    adata = adata.copy() if copy else adata
    key = view["embedding_key"]
    coordinates = get_coordinates(adata, key, view.get("dims", (0, 1, 2)))
    key_added = key_added or f"{key}_view"
    adata.obsm[key_added] = project(coordinates, view).astype(np.float32)
    record = adata.uns.setdefault("scexplore3d", {})
    views = record.setdefault("views", {})
    views[key_added] = _uns_safe(view)
    return adata if copy else None
