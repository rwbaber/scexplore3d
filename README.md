# scExplore3D

**Explore 3D single-cell embeddings in Jupyter or in the browser.**

Rotate a 3D embedding, colour it by annotations, genes or gene signatures, share it as a
single offline HTML file, and save any view as exact 2D coordinates for your `AnnData`.

**[Live demo](https://rwbaber.github.io/scexplore3d/)**

- **Annotations:** colour by any `obs` column. Click legend entries to show or hide them.
- **Genes and signatures:** type one gene to show its expression, or several genes to show a signature score (`sc.tl.score_genes` method).
- **Any embedding:** any `obsm` entry with 3 or more columns. `embed_3d` computes one with UMAP, PaCMAP, t-SNE, PHATE, TriMap and others.
- **Views:** save the current view as a small JSON file and apply it in Python to get the 2D coordinates of every cell.
- **View scores:** each viewing direction gets a score, shown as a map: label-free, or by how well the categories of the current colour are separated.
- **Four ways to use it:** a Jupyter widget, a local browser session, a standalone HTML file and a command line.

## Install

Install directly from GitHub (needs `git`):

```bash
pip install "scexplore3d[widget] @ git+https://github.com/rwbaber/scexplore3d"
```

To update to the latest version, run the same command with `--force-reinstall --no-deps`.

The core needs `numpy`, `scipy`, `scikit-learn` and `anndata`. Extras: `widget` (anywidget),
`umap` (scanpy), `pacmap`, `all`. Other embedding packages are only needed if you use them.

## Quick start

### Jupyter

```python
import scanpy as sc
import scexplore3d as sx3

sx3.embed_3d(adata, "umap")          # -> adata.obsm["X_umap_3d"]
sx3.score_views(adata, "X_umap_3d")  # optional: view scores

w = sx3.show(adata, color=["cell_type", "leiden"])
w                                    # rotate, explore, then click "Use in Python"
```

```python
w.apply(adata)                       # -> adata.obsm["X_umap_3d_view"]
sc.pl.embedding(adata, basis="X_umap_3d_view", color="cell_type")
```

In the widget, gene search reads every gene in `adata` (`X`, a layer or `raw`; use
log-normalised values). Setting `w.view = sx3.best_view(adata, "X_umap_3d")` moves the camera.

### Browser

```python
sx3.serve(adata)                     # or, in a terminal: scexplore3d serve data.h5ad
```

Opens the viewer in your browser, served from your computer. As in the widget, every gene is
available. Stop it with Ctrl+C.

### Standalone HTML

```python
sx3.write_html(adata, "explore.html", color=["cell_type", "CD14", "MS4A1"])
```

The file works offline and can be shared. Genes named in `color` appear in the Genes box;
`genes=[...]` or `genes="hvg"` stores more genes for search (about 1 byte per cell and gene).
Click **Save view** in the browser, then:

```python
sx3.apply_view(adata, "scexplore3d_view_X_umap_3d.json")
```

### Command line

```bash
scexplore3d list data.h5ad
scexplore3d embed data.h5ad -m umap -o data_3d.h5ad
scexplore3d serve data_3d.h5ad
scexplore3d html data_3d.h5ad -o explore.html
scexplore3d apply data_3d.h5ad scexplore3d_view_X_umap_3d.json -o coords.csv   # or .npz / .h5ad
```

## Compute a 3D embedding

```python
sx3.embed_3d(adata, "umap")                       # scanpy, on the sc.pp.neighbors graph
sx3.embed_3d(adata, "pacmap", use_rep="X_scVI")   # short names: sx3.available_methods()
sx3.embed_3d(adata, phate.PHATE(knn=10))          # any estimator with fit_transform
sx3.embed_3d(adata, my_function, key_added="X_mine_3d")   # any f(latent) -> (n_cells, 3)
```

For `"umap"`, the 3D fit uses the existing neighbour graph and the `min_dist`/`spread` of an
existing 2D UMAP. Method, parameters and package versions are recorded in
`adata.uns["scexplore3d"]["embeddings"]`.

## Viewer controls

| Control | Effect |
|---|---|
| Drag, arrow keys | Rotate |
| Shift+drag, Q/E, ⟲ ⟳ | Spin in the image plane |
| Wheel, right/Ctrl+drag | Zoom, pan |
| Snap 1–2 / 1–3 / 2–3 | Look along an embedding axis |
| Level, Mirror | Make the longest axis horizontal; mirror left–right |
| Flat 2D (random order) | Show the view as a plain 2D scatter plot |
| Label-free | All cells in one colour |
| Score map | Click or drag to look from any direction; Best view / Next good view jump to top-scoring directions. Label-free / By colour switches the score |
| Genes box | One gene: expression. Several genes: signature score |
| Save view, Use in Python, Load view, PNG | Export or load a view |

## Details

**Views.** The 3D coordinates are centred and scaled uniformly, and a view is a 2×3
orthonormal matrix `B`: the 2D coordinates are `((X − center) / scale) @ B.T`. The view file
stores `B`, the normalisation and checksums of the cells and coordinates; `apply_view` checks
them before projecting (`strict=False` only warns). Applied views are recorded in
`adata.uns["scexplore3d"]["views"]`, and `sx3.summary(adata)` prints them.

**View scores.** For each of 400 viewing directions, the score is the fraction of each
cell's 15 nearest neighbours in a reference space (the representation behind
`sc.pp.neighbors`, else `X_pca`) that are also among its 15 nearest neighbours in 2D,
computed on 5,000 sampled cells. Cell annotations are not used.

**Separation by colour.** For a categorical colour, the score is the share of each cell's 15
nearest neighbours in 2D that have the same label, averaged per category and then over
categories. `sx3.best_view(adata, "X_umap_3d", labels="cell_type")` returns the best view
for this score in Python.

## License

BSD-3-Clause
