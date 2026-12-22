"""Build the live demo (docs/index.html) from a public PBMC reference dataset.

Data: Hao et al. (2021), Cell 184:3573-3587, GEO GSE164378 (3' RNA, 161,764 cells,
cell types annotated at three levels). Up to 1,000 cells per level-2 cell type are
sampled; cells labelled as doublets are removed. The RNA matrix (1 GB) is
downloaded once to data/hao2021/. Requires scanpy, pacmap and phate.

    python docs/make_demo.py
"""

import gzip
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

import scexplore3d as sx3

ROOT = Path(__file__).parent
DATA = ROOT.parent / "data" / "hao2021"
OUT = ROOT / "index.html"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo"
FILES = {
    "meta": f"{GEO}/series/GSE164nnn/GSE164378/suppl/GSE164378_sc.meta.data_3P.csv.gz",
    "barcodes": f"{GEO}/samples/GSM5008nnn/GSM5008737/suppl/GSM5008737_RNA_3P-barcodes.tsv.gz",
    "features": f"{GEO}/samples/GSM5008nnn/GSM5008737/suppl/GSM5008737_RNA_3P-features.tsv.gz",
    "matrix": f"{GEO}/samples/GSM5008nnn/GSM5008737/suppl/GSM5008737_RNA_3P-matrix.mtx.gz",
}
CELLS_PER_TYPE = 1000
METHODS = ["umap", "pacmap", "tsne", "phate"]
GENES = ["CD3E", "CD4", "CD8A", "IL7R", "CCR7", "FOXP3", "TRDC", "KLRB1", "NKG7", "GNLY",
         "MS4A1", "CD79A", "JCHAIN", "CD14", "LYZ", "FCGR3A", "FCER1A", "CLEC10A", "CLEC9A",
         "CLEC4C", "PPBP", "HBB", "CD34", "MKI67"]


def fetch(name: str) -> Path:
    path = DATA / FILES[name].rsplit("/", 1)[1]
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        print(f"downloading {path.name}")
        urllib.request.urlretrieve(FILES[name], path)
    return path


def load() -> ad.AnnData:
    """Sampled cells with raw counts; cached in data/hao2021/sampled.h5ad."""
    cache = DATA / "sampled.h5ad"
    if cache.exists():
        return ad.read_h5ad(cache)
    meta = pd.read_csv(fetch("meta"), index_col=0)
    barcodes = pd.read_csv(fetch("barcodes"), header=None)[0].to_numpy()
    assert (barcodes == meta.index.to_numpy()).all()
    features = pd.read_csv(fetch("features"), header=None, sep="\t")

    rng = np.random.default_rng(0)
    chosen = []
    for _, cells in meta[meta["celltype.l2"] != "Doublet"].groupby("celltype.l2").groups.items():
        cells = np.asarray(cells)
        chosen.extend(rng.choice(cells, size=min(CELLS_PER_TYPE, len(cells)), replace=False))
    selected = np.flatnonzero(meta.index.isin(chosen))
    column = np.full(len(meta), -1)
    column[selected] = np.arange(len(selected))

    # stream the matrix (genes x cells, 1-based) and keep only the sampled cells
    rows, cols, values = [], [], []
    with gzip.open(fetch("matrix"), "rt") as handle:
        line = handle.readline()
        while line.startswith("%"):
            line = handle.readline()
        for chunk in pd.read_csv(handle, sep=" ", header=None, names=["gene", "cell", "value"],
                                 dtype={"gene": np.int32, "cell": np.int32, "value": np.float32},
                                 chunksize=20_000_000):
            new = column[chunk["cell"].to_numpy() - 1]
            mask = new >= 0
            rows.append(new[mask])
            cols.append(chunk["gene"].to_numpy()[mask] - 1)
            values.append(chunk["value"].to_numpy()[mask])
    counts = sp.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(len(selected), len(features)))

    obs = meta.iloc[selected][["donor", "time", "celltype.l1", "celltype.l2", "celltype.l3", "Phase"]]
    obs.columns = ["donor", "day", "cell_type_l1", "cell_type", "cell_type_l3", "phase"]
    obs = obs.astype({"day": str}).astype("category")
    adata = ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=features[1].to_numpy()))
    adata.var_names_make_unique()
    adata.write_h5ad(cache, compression="gzip")
    return adata


def main() -> None:
    adata = load()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=50, random_state=0)
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata, random_state=0)

    for method in METHODS:
        sx3.embed_3d(adata, method)
        sx3.score_views(adata, f"X_{method}_3d")

    genes = [gene for gene in GENES if gene in adata.raw.var_names]
    sx3.write_html(
        adata, OUT, keys=[f"X_{method}_3d" for method in METHODS],
        color=["cell_type", "cell_type_l1", "cell_type_l3", "donor", "day", "phase", *genes], use_raw=True,
        genes="hvg", title="scexplore3d demo: human PBMCs",
        description=(
            f"{adata.n_obs:,} human peripheral blood mononuclear cells from "
            '<a href="https://doi.org/10.1016/j.cell.2021.04.048">Hao et al., Cell 2021</a> '
            '(<a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378">GEO GSE164378</a>), '
            f"up to {CELLS_PER_TYPE:,} cells per cell type, with the cell-type labels of the original study. "
            'Package and code: <a href="https://github.com/rwbaber/scexplore3d">github.com/rwbaber/scexplore3d</a>.'
        ),
    )
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) for {adata.n_obs} cells")


if __name__ == "__main__":
    main()
