"""Candidate-panel pilot. Run with the installed package and Kang H5AD nearby."""
from pathlib import Path
import anndata as ad
from arboreto.core import EARLY_STOP_WINDOW_LENGTH, SGBM_KWARGS, fit_model
import numpy as np
import pandas as pd
from gene_partners import predictive_network

root = Path(__file__).resolve().parent
a = ad.read_h5ad(root / "kang.h5ad")
a.var_names = a.var.symbol.astype(str)
a.var_names_make_unique()
tfs = ["SPI1","CEBPB","STAT1","IRF1","IRF7","NFKB1"]
others = ["VIM","LYZ","VCAN","S100A8","S100A9","IFIT1"]
targets = ["SLC11A1","ISG15","CD74"]
panels = {"TF": tfs, "non-TF": others, "combined": tfs + others}
folds, importance, edges = [], [], []
for condition, indices in a.obs.groupby("condition", observed=True).indices.items():
    cells = a[indices]
    donors = cells.obs.donor.to_numpy()
    network = predictive_network(cells,predictors=panels["combined"],targets=targets,random_state=17)
    edges.append(network.assign(condition=condition))
    for name, genes in panels.items():
        x = cells[:, genes].X.toarray()
        for target in targets:
            y = cells[:, target].X.toarray().ravel()
            for donor in np.unique(donors):
                test = donors == donor
                model = fit_model("GBM", SGBM_KWARGS, x[~test], y[~test],
                                  EARLY_STOP_WINDOW_LENGTH, 17)
                err = np.square(y[test]-model.predict(x[test])).sum()
                null = np.square(y[test]-y[~test].mean()).sum()
                folds.append((condition,target,name,donor,1-err/null))
                if name=="combined":
                    for rank,j in enumerate(np.argsort(-model.feature_importances_,kind="stable"),1):
                        importance.append((condition,target,donor,genes[j],rank,model.feature_importances_[j]))
out = root/"non-tf-results"
out.mkdir(exist_ok=True)
f = pd.DataFrame(folds,columns=["condition","target","panel","held_out_donor","predictive_R2"])
f.to_csv(out/"folds.csv",index=False)
pd.concat(edges).to_csv(out/"network.csv",index=False)
r = pd.DataFrame(importance,columns=["condition","target","held_out_donor","source","rank","fraction_importance"])
r.to_csv(out/"edge-stability.csv",index=False)
wide=f.pivot(index=["condition","target","held_out_donor"],columns="panel",values="predictive_R2")
wide["gain"]=wide.combined-wide.TF
wide["improved"]=wide.gain>0
print(wide.groupby(["condition","target"]).median().round(3))
print(wide.improved.groupby(["condition","target"]).sum())
print(r.query("rank==1").groupby(["condition","target","source"]).size())
