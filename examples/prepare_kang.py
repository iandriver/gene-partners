"""Build the tutorial H5AD from GEO series GSE96583 supplementary files."""
import gzip
import sys
import tarfile
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread

def prepare(directory, output):
    meta = pd.read_csv(directory/"GSE96583_batch2.total.tsne.df.tsv.gz",sep="\t",index_col=0)
    genes = pd.read_csv(directory/"GSE96583_batch2.genes.tsv.gz",sep="\t",header=None)
    var = pd.DataFrame({"symbol":genes.iloc[:,1].values},index=genes.iloc[:,0])
    var.index.name = "gene_id"
    parts=[]
    with tarfile.open(directory/"GSE96583_RAW.tar") as archive:
        for sample,batch,status in [("GSM2560248","2.1","ctrl"),("GSM2560249","2.2","stim")]:
            obs=meta.query("cell == 'CD14+ Monocytes' and multiplets == 'singlet' and stim == @status")[["ind","stim"]].copy()
            bars=pd.Index(pd.read_csv(archive.extractfile(sample+"_barcodes.tsv.gz"),compression="gzip",header=None)[0])
            # Shared barcodes in the second library received a suffix in GEO metadata.
            keys=obs.index.str.replace(r"-11$","-1",regex=True) if status=="stim" else obs.index
            cols=bars.get_indexer(keys)
            assert keys.is_unique and (cols>=0).all()
            with gzip.open(archive.extractfile(f"{sample}_{batch}.mtx.gz")) as f:
                x=mmread(f).tocsc()[:,cols].T.tocsr()
            parts.append(ad.AnnData(x,obs=obs,var=var))
    a=ad.concat(parts,merge="same",index_unique="-")
    a.obs=a.obs.rename(columns={"ind":"donor","stim":"condition"})
    a.var_names_make_unique()
    a.layers["counts"]=a.X.copy()
    depth=np.asarray(a.X.sum(axis=1)).ravel()
    a.X=a.X.astype(float).multiply((1e4/depth)[:,None]).tocsr()
    np.log1p(a.X.data,out=a.X.data)
    a.write_h5ad(output,compression="gzip")

if __name__=="__main__":
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
