"""Command line: ``scexplore3d serve|html|apply|embed|list``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _read(path: str, need_matrix: bool = False):
    import anndata as ad

    return ad.read_h5ad(path) if need_matrix else ad.read_h5ad(path, backed="r")


def _html(args) -> None:
    from ._html import write_html

    probe = _read(args.h5ad)
    need_matrix = bool(args.color) and any(name not in probe.obs.columns for name in args.color)
    adata = _read(args.h5ad, need_matrix=True) if need_matrix else probe
    initial = None
    if args.view:
        from ._core import load_view

        initial = load_view(args.view)
    scores = {"auto": "auto", "yes": True, "no": False}[args.scores]
    out = write_html(
        adata, args.output or Path(args.h5ad).with_suffix(".scexplore3d.html"), args.keys, args.color,
        scores=scores, reference=None if args.reference == "self" else args.reference,
        layer=args.layer, use_raw=args.use_raw, max_cells=args.max_cells, initial_view=initial,
        title=args.title or Path(args.h5ad).stem, description=args.description,
        genes=None if args.genes == ["none"] else (args.genes[0] if args.genes in (["hvg"], ["all"]) else args.genes),
        score_kwargs={"n_directions": args.n_directions, "n_cells": args.score_cells, "n_neighbors": args.k},
    )
    print(f"Wrote {out}  ({out.stat().st_size / 1e6:.1f} MB). Open it in a browser.")


def _serve(args) -> None:
    from ._serve import serve

    adata = _read(args.h5ad, need_matrix=True)
    initial = None
    if args.view:
        from ._core import load_view

        initial = load_view(args.view)
    serve(
        adata, args.keys, args.color, scores={"auto": "auto", "yes": True, "no": False}[args.scores],
        reference=None if args.reference == "self" else args.reference, layer=args.layer, use_raw=args.use_raw,
        max_cells=args.max_cells, initial_view=initial, title=args.title or Path(args.h5ad).stem,
        port=args.port, open_browser=not args.no_browser,
    )


def _apply(args) -> None:
    import numpy as np
    import pandas as pd

    from ._core import apply_view, load_view

    view = load_view(args.view)
    output = Path(args.output)
    adata = _read(args.h5ad, need_matrix=output.suffix == ".h5ad")
    if output.suffix != ".h5ad":
        adata = adata.to_memory() if getattr(adata, "isbacked", False) else adata
    key = args.key_added or f"{view['embedding_key']}_view"
    apply_view(adata, view, key, strict=not args.no_strict)
    coordinates = adata.obsm[key]
    if output.suffix == ".h5ad":
        adata.write_h5ad(output)
    elif output.suffix == ".npz":
        np.savez_compressed(output, cell_ids=adata.obs_names.to_numpy(dtype=str), **{key: coordinates})
    else:
        sep = "\t" if output.suffix in {".tsv", ".txt"} else ","
        pd.DataFrame(coordinates, index=adata.obs_names, columns=[f"{key}_1", f"{key}_2"]).to_csv(output, sep=sep)
    print(f"Wrote {output} ({key}: {coordinates.shape[0]} cells x 2)")


def _embed(args) -> None:
    import anndata as ad

    from ._embed import embed_3d

    adata = ad.read_h5ad(args.h5ad)
    kwargs = {}
    if args.method == "umap" and "neighbors" not in adata.uns:
        import scanpy as sc

        sc.pp.neighbors(adata, n_neighbors=args.n_neighbors or 15, use_rep=args.use_rep)
    elif args.method in {"pacmap", "trimap", "isomap", "umap-learn"} and args.n_neighbors:
        kwargs["n_inliers" if args.method == "trimap" else "n_neighbors"] = args.n_neighbors
    elif args.method == "phate" and args.n_neighbors:
        kwargs["knn"] = args.n_neighbors
    key = embed_3d(adata, args.method, args.key_added, use_rep=args.use_rep, random_state=args.seed, **kwargs)
    adata.write_h5ad(args.output)
    print(f"Wrote {args.output} with obsm[{key!r}]")


def _list(args) -> None:
    from ._core import find_embeddings
    from ._payload import default_colors

    adata = _read(args.h5ad)
    print(f"{adata.n_obs} cells")
    print("Embeddings (>= 3 columns):", ", ".join(f"{k} {adata.obsm[k].shape[1]}D" for k in find_embeddings(adata)) or "none")
    print("2D embeddings:", ", ".join(k for k in adata.obsm.keys() if adata.obsm[k].shape[1] == 2) or "none")
    print("Categorical obs columns:", ", ".join(default_colors(adata)) or "none")
    print("Stored views:", ", ".join(adata.uns.get("scexplore3d", {}).get("views", {}).keys()) or "none")


def main(argv=None) -> None:
    from ._embed import available_methods

    parser = argparse.ArgumentParser(prog="scexplore3d", description="Explore 3D single-cell embeddings.")
    commands = parser.add_subparsers(dest="command", required=True)

    served = commands.add_parser("serve", help="open the viewer in a browser with live access to every gene")
    served.add_argument("h5ad")
    served.add_argument("-k", "--keys", nargs="+", help="obsm keys (default: all with >= 3 columns)")
    served.add_argument("-c", "--color", nargs="+", help="obs columns and/or genes (default: categorical obs columns)")
    served.add_argument("--scores", choices=["auto", "yes", "no"], default="yes", help="view scores (default: yes)")
    served.add_argument("--reference", default="auto", help="obsm key whose neighbours to preserve (default: auto)")
    served.add_argument("--layer")
    served.add_argument("--use-raw", action="store_true")
    served.add_argument("--max-cells", type=int, help="display a random subset")
    served.add_argument("--view", help="view JSON to open at")
    served.add_argument("--title")
    served.add_argument("--port", type=int, default=8765)
    served.add_argument("--no-browser", action="store_true", help="do not open a browser")
    served.set_defaults(func=_serve)

    html = commands.add_parser("html", help="write a standalone HTML viewer")
    html.add_argument("h5ad")
    html.add_argument("-o", "--output", help="output .html (default: <input>.scexplore3d.html)")
    html.add_argument("-k", "--keys", nargs="+", help="obsm keys (default: all with >= 3 columns)")
    html.add_argument("-c", "--color", nargs="+", help="obs columns and/or genes (default: categorical obs columns)")
    html.add_argument("--scores", choices=["auto", "yes", "no"], default="yes", help="label-free view scores (default: yes)")
    html.add_argument("--reference", default="auto", help="obsm key whose neighbours to preserve (default: auto; 'self' = the 3D embedding)")
    html.add_argument("--n-directions", type=int, default=400)
    html.add_argument("--score-cells", type=int, default=5000)
    html.add_argument("-n", "--k", type=int, default=15, help="neighbours per cell for scoring")
    html.add_argument("--genes", nargs="+", default=["none"],
                      help="genes stored for search and signature scores: none (default), hvg, all, or names")
    html.add_argument("--layer")
    html.add_argument("--use-raw", action="store_true")
    html.add_argument("--max-cells", type=int, help="display a random subset (views still apply to all cells)")
    html.add_argument("--view", help="view JSON to open at")
    html.add_argument("--title")
    html.add_argument("--description", help="extra text under the title, e.g. the data source")
    html.set_defaults(func=_html)

    apply = commands.add_parser("apply", help="project cells with a saved view JSON")
    apply.add_argument("h5ad")
    apply.add_argument("view")
    apply.add_argument("-o", "--output", required=True, help=".csv/.tsv/.npz for coordinates only, or .h5ad for a full copy")
    apply.add_argument("--key-added")
    apply.add_argument("--no-strict", action="store_true", help="warn instead of failing on checksum mismatch")
    apply.set_defaults(func=_apply)

    embed = commands.add_parser("embed", help="compute a 3D embedding (writes a new .h5ad)")
    embed.add_argument("h5ad")
    embed.add_argument("-o", "--output", required=True)
    embed.add_argument("-m", "--method", choices=available_methods(), default="umap")
    embed.add_argument("--use-rep")
    embed.add_argument("--n-neighbors", type=int)
    embed.add_argument("--key-added")
    embed.add_argument("--seed", type=int, default=0)
    embed.set_defaults(func=_embed)

    listing = commands.add_parser("list", help="show embeddings and colour columns")
    listing.add_argument("h5ad")
    listing.set_defaults(func=_list)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (KeyError, ValueError, ImportError) as error:
        sys.exit(f"scexplore3d: {error}")


if __name__ == "__main__":
    main()
