"""Run with the processed Scanpy PBMC3k H5AD and the Hao 5-prime GEO directory."""
import argparse
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import mmread

from gene_partners import gene_partners


def hao_monocytes(directory):
    meta = pd.read_csv(directory / "GSE164378_sc.meta.data_5P.csv.gz", index_col=0)
    meta = meta.loc[(meta.time == 0) & (meta["celltype.l2"] == "CD14 Mono")]
    prefix = "GSM5008740_RNA_5P-"
    bars = pd.read_csv(directory / (prefix + "barcodes.tsv.gz"), header=None)[0]
    cols = pd.Index(bars).get_indexer(meta.index)
    if min(cols) < 0 or not meta.index.is_unique:
        raise ValueError("Metadata and expression barcodes do not match")
    features = pd.read_csv(directory / (prefix + "features.tsv.gz"), header=None, sep="\t")
    counts = mmread(directory / (prefix + "matrix.mtx.gz")).tocsc()[:, cols].T.tocsr()
    depth = np.asarray(counts.sum(axis=1)).ravel()
    x = counts.astype(float).multiply((1e4 / depth)[:, None]).tocsr()
    np.log1p(x.data, out=x.data)
    a = ad.AnnData(x, obs=meta[["donor"]].copy(), var=pd.DataFrame(index=pd.Index(features[1], name="symbol")))
    a.var_names_make_unique()
    return a


def pair(a, seed, partner, groupby):
    # Selecting two columns preserves their Pearson r and keeps this example small.
    hits = gene_partners(a[:, [seed, partner]], seed, groupby=groupby)
    return hits.assign(group=hits["group"] if groupby else "All cells")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbmc3k", type=Path)
    parser.add_argument("hao", type=Path)
    args = parser.parse_args()
    blood = ad.read_h5ad(args.pbmc3k).raw.to_adata()
    hao = hao_monocytes(args.hao)
    blood_hits = pd.concat([pair(blood, "CD3D", "CD3E", g) for g in [None, "louvain"]])
    hao_hits = pair(hao, "SLC11A1", "VIM", "donor")
    out = Path(__file__).resolve().parents[1] / "docs" / "figures"
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, table, title in zip(axes, [blood_hits, hao_hits],
                                ["PBMC3k · CD3D and CD3E", "Hao monocytes · SLC11A1 and VIM"]):
        ax.scatter(table.r, table.group.astype(str))
        ax.axvline(0, color="gray", lw=0.8)
        ax.set(title=title, xlabel="Pearson correlation")
        print(table[["group", "n_cells", "r"]].to_string(index=False))
    fig.savefig(out / "other-datasets.png", dpi=180)


if __name__ == "__main__":
    main()
