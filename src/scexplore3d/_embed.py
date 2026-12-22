"""Compute a 3D embedding into its own ``obsm`` key, with any embedding method.

A 2D embedding cannot be turned into 3D: the method must be fitted again with
three output dimensions on the latent representation. Nearly all methods share
the same interface for that (``Method(n_components=3).fit_transform(latent)``),
so one function covers them: a short name for common methods, any estimator
object with ``fit_transform``, or a plain function ``f(latent) -> (n_cells, 3)``.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import warnings
from typing import Any, Callable

import numpy as np

# Argument names that methods use for the output dimension.
DIM_PARAMS = ("n_components", "n_dims", "n_dim", "dim", "dimensions")

# name -> (module, class, output-dimension argument, pip package)
METHODS = {
    "pacmap": ("pacmap", "PaCMAP", "n_components", "pacmap"),
    "trimap": ("trimap", "TRIMAP", "n_dims", "trimap"),
    "phate": ("phate", "PHATE", "n_components", "phate"),
    "tsne": ("sklearn.manifold", "TSNE", "n_components", "scikit-learn"),
    "isomap": ("sklearn.manifold", "Isomap", "n_components", "scikit-learn"),
    "mds": ("sklearn.manifold", "MDS", "n_components", "scikit-learn"),
    "spectral": ("sklearn.manifold", "SpectralEmbedding", "n_components", "scikit-learn"),
    "umap-learn": ("umap", "UMAP", "n_components", "umap-learn"),
}
# Extra arguments for fit_transform (not the constructor), per method.
FIT_DEFAULTS = {"pacmap": {"init": "pca"}}


def available_methods() -> list[str]:
    """Short names accepted by :func:`embed_3d`."""
    return ["umap", *METHODS]


def _representation(adata, use_rep: str | None) -> tuple[np.ndarray, str]:
    if use_rep is None:
        params = adata.uns.get("neighbors", {}).get("params", {}) if "neighbors" in adata.uns else {}
        use_rep = params.get("use_rep") or ("X_pca" if "X_pca" in adata.obsm else None)
    if use_rep is None:
        raise ValueError("Give use_rep (e.g. 'X_pca' or 'X_scVI'); no default representation found.")
    if use_rep not in adata.obsm:
        raise KeyError(f"{use_rep!r} not in adata.obsm")
    values = adata.obsm[use_rep]
    return np.asarray(values.to_numpy() if hasattr(values, "to_numpy") else values, dtype=np.float32), str(use_rep)


def _accepts(target, name: str) -> bool:
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters or any(p.kind is p.VAR_KEYWORD for p in parameters.values())


def _package_version(obj) -> str | None:
    root = type(obj).__module__.split(".")[0] if not inspect.isfunction(obj) else obj.__module__.split(".")[0]
    for distribution in importlib.metadata.packages_distributions().get(root, [root]):
        try:
            return f"{distribution} {importlib.metadata.version(distribution)}"
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _simple_params(obj) -> dict:
    params = obj.get_params() if hasattr(obj, "get_params") else {}
    return {str(k): v for k, v in params.items() if isinstance(v, (str, int, float, bool)) and not isinstance(v, np.generic)}


def _set_three_dims(estimator) -> None:
    """Set the output dimension of a user-supplied estimator to 3 where we can find it."""
    for name in DIM_PARAMS:
        if hasattr(estimator, name):
            if getattr(estimator, name) != 3:
                warnings.warn(f"setting {type(estimator).__name__}.{name} = 3 (was {getattr(estimator, name)})", stacklevel=3)
                if hasattr(estimator, "set_params"):
                    estimator.set_params(**{name: 3})
                else:
                    setattr(estimator, name, 3)
            return


def _builtin(name: str, random_state: int, kwargs: dict, n_obs: int):
    module_name, class_name, dim_param, package = METHODS[name]
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ImportError(f"method {name!r} needs the package {package!r}: pip install {package}") from error
    cls = getattr(module, class_name)
    kwargs = {dim_param: 3, **kwargs}
    if random_state is not None and "random_state" not in kwargs and _accepts(cls, "random_state"):
        kwargs["random_state"] = random_state
    if name in {"mds", "isomap"} and n_obs > 20000:
        warnings.warn(f"{name} needs memory growing with n_cells²; {n_obs} cells may be too many", stacklevel=3)
    if name == "mds" and "n_init" not in kwargs and _accepts(cls, "n_init"):
        kwargs["n_init"] = 1
    return cls(**kwargs)


def _scanpy_umap(adata, key_added: str, random_state: int, kwargs: dict, record: dict) -> None:
    """3D UMAP on the existing neighbour graph, with the curve parameters of the existing 2D UMAP."""
    import scanpy as sc

    neighbors_key = kwargs.get("neighbors_key") or "neighbors"
    if neighbors_key not in adata.uns:
        raise ValueError("Run sc.pp.neighbors(adata, use_rep=...) first; UMAP uses that graph.")
    previous_params = adata.uns.get("umap", {}).get("params", {}) if "umap" in adata.uns else {}
    if not {"min_dist", "spread", "a", "b"} & set(kwargs) and {"a", "b"} <= set(previous_params):
        # match the 2D UMAP (scanpy stores min_dist/spread as the fitted curve parameters a, b)
        kwargs = {**kwargs, "a": float(previous_params["a"]), "b": float(previous_params["b"])}
        record["matched_2d_umap_params"] = True
    previous = adata.obsm.get("X_umap")
    previous_uns = adata.uns.get("umap")
    try:
        sc.tl.umap(adata, n_components=3, random_state=random_state, **kwargs)
        adata.obsm[key_added] = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
    finally:
        if previous is not None:
            adata.obsm["X_umap"] = previous
        else:
            adata.obsm.pop("X_umap", None)
        if previous_uns is not None:
            adata.uns["umap"] = previous_uns
        else:
            adata.uns.pop("umap", None)
    graph = adata.uns[neighbors_key].get("params", {})
    record.update({k: v for k, v in kwargs.items() if isinstance(v, (str, int, float, bool))})
    record["use_rep"] = str(graph.get("use_rep", "X_pca"))
    record["n_neighbors"] = int(graph.get("n_neighbors", -1))
    record["package"] = f"scanpy {importlib.metadata.version('scanpy')}"


def embed_3d(
    adata,
    method: str | Any | Callable = "umap",
    key_added: str | None = None,
    *,
    use_rep: str | None = None,
    random_state: int | None = 0,
    fit_kwargs: dict | None = None,
    **kwargs,
) -> str:
    """Fit a 3D embedding and store it in ``adata.obsm[key_added]``.

    Parameters
    ----------
    method
        One of three forms:

        * a short name: ``"umap"`` (scanpy, on the existing ``sc.pp.neighbors`` graph,
          reusing the curve parameters of an existing 2D UMAP; ``X_umap`` is left untouched),
          ``"pacmap"``, ``"trimap"``, ``"phate"``, ``"tsne"``, ``"isomap"``, ``"mds"``,
          ``"spectral"`` or ``"umap-learn"`` (UMAP directly on ``use_rep``);
        * any estimator object with ``fit_transform``, e.g. ``phate.PHATE(knn=10)``.
          Its output dimension (``n_components``, ``n_dims``, …) is set to 3;
        * a function ``f(latent) -> array of shape (n_cells, 3)``.
    use_rep
        ``obsm`` key of the input (default: the representation behind the neighbour
        graph, else ``X_pca``). Not used by ``"umap"``, which uses the graph.
    random_state
        Seed, passed to methods that accept ``random_state``.
    fit_kwargs
        Extra arguments for ``fit_transform`` (e.g. ``{"init": "pca"}`` for PaCMAP).
    kwargs
        Constructor arguments for a short-name method (or ``sc.tl.umap`` arguments).

    Returns the ``obsm`` key. Method, parameters, input and package version are
    recorded in ``adata.uns['scexplore3d']['embeddings'][key]``.
    """
    record: dict[str, Any] = {"random_state": random_state}
    if isinstance(method, str):
        name = method.lower()
        record["method"] = name
        key_added = key_added or f"X_{name.replace('-', '_')}_3d"
        if name == "umap":
            _scanpy_umap(adata, key_added, random_state, kwargs, record)
            return _finish(adata, key_added, record)
        if name not in METHODS:
            raise ValueError(f"unknown method {method!r}; use one of {available_methods()}, an estimator object or a function")
        estimator = _builtin(name, random_state, kwargs, adata.n_obs)
        fit_kwargs = {**FIT_DEFAULTS.get(name, {}), **(fit_kwargs or {})}
    elif hasattr(method, "fit_transform"):
        if kwargs:
            raise TypeError("pass constructor arguments to the estimator itself, not to embed_3d")
        estimator = method
        name = type(estimator).__name__
        record["method"] = f"{type(estimator).__module__}.{name}"
        key_added = key_added or f"X_{name.lower()}_3d"
        _set_three_dims(estimator)
        fit_kwargs = fit_kwargs or {}
    elif callable(method):
        estimator = None
        name = getattr(method, "__name__", "custom")
        record["method"] = f"{getattr(method, '__module__', '')}.{name}".lstrip(".")
        key_added = key_added or f"X_{name.lower()}_3d"
    else:
        raise TypeError("method must be a name, an object with fit_transform, or a function")

    latent, record["use_rep"] = _representation(adata, use_rep)
    if estimator is None:
        result = method(latent, **kwargs)
        version = _package_version(method)
    else:
        result = estimator.fit_transform(latent, **fit_kwargs)
        record.update({f"param_{k}": v for k, v in _simple_params(estimator).items()})
        record.update({f"fit_{k}": v for k, v in fit_kwargs.items() if isinstance(v, (str, int, float, bool))})
        version = _package_version(estimator)
    if version:
        record["package"] = version
    result = np.asarray(result.to_numpy() if hasattr(result, "to_numpy") else result, dtype=np.float32)
    if result.shape != (adata.n_obs, 3):
        raise ValueError(f"{record['method']} returned shape {result.shape}; expected ({adata.n_obs}, 3)")
    if not np.isfinite(result).all():
        raise ValueError(f"{record['method']} returned non-finite coordinates")
    adata.obsm[key_added] = result
    return _finish(adata, key_added, record)


def _finish(adata, key_added: str, record: dict) -> str:
    record = {k: v for k, v in record.items() if v is not None}
    adata.uns.setdefault("scexplore3d", {}).setdefault("embeddings", {})[key_added] = record
    return key_added
