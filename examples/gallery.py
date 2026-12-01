"""Generate the static gallery and self-contained interactive target network."""
from pathlib import Path
from tempfile import TemporaryDirectory
import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gene_partners import gene_partners, bigsur_partners, grnboost_targets, paired_change, pl

root=Path(__file__).resolve().parent
out=root/"gallery"
out.mkdir(exist_ok=True)
a=ad.read_h5ad(root/"kang.h5ad")
# Preserve the full count layer and use unique display labels in this example.
a.var_names=a.var.symbol.astype(str)
a.var_names_make_unique()
seed="SLC11A1"
groups={key:a[a.obs.condition==key] for key in ("ctrl","stim")}
hits=gene_partners(a,seed,groupby="condition")
pairs=paired_change(a,seed,condition="condition",donor="donor",control="ctrl",treated="stim")[1]
panels=[]
def save(fig,name,caption):
    fig.savefig(out/(name+".png"),dpi=150,bbox_inches="tight")
    plt.close(fig)
    panels.append((name,caption))

save(pl.partners(hits,seed),"partners","Partners ordered by their strongest absolute correlation in either condition.")
save(pl.pair(groups["ctrl"],seed,"VIM"),"pair","Control monocytes. The density panel contains jointly nonzero cells. The bars account for every cell.")
save(pl.paired_change(pairs,seed,"VIM"),"paired-change","Each line follows the same donor across conditions.")
donors=pairs.melt(id_vars=["seed","gene","donor"],value_vars=["r_control","r_treated"],var_name="condition",value_name="r")
save(pl.donor_correlations(donors,seed,partners=["VIM","S100A9","ISG15"],study="condition",donor="donor"),
     "donors","One dot per donor and one diamond per condition median.")
control=hits[hits.group=="ctrl"].set_index("gene").r
within=pairs.groupby("gene").r_control.median()
big=bigsur_partners(groups["ctrl"],seed,cv=.5).set_index("gene").mcPCC
save(pl.ranking({"Pooled Pearson":control,"Median donor r":within,"BigSur":big},genes=["PLAUR","BTG1","DDIT4"]),
     "ranks","Control cells. Lines connect ranks and labels give each method’s own score. BigSur uses raw counts with CV 0.5.")
modules={"Interferon response":["ISG15","IFIT1","IFIT2","IFIT3","MX1","OAS1"],
         "Myeloid markers":["S100A8","S100A9","LYZ","FCN1","VCAN"],
         "Ribosomal":["RPS3","RPS6","RPL13","RPL19","RPLP0"]}
save(pl.module_preservation(groups["ctrl"],groups["stim"],modules["Interferon response"]),
     "preservation","Illustrative interferon gene set. Every panel uses the gene order learned in control cells. Gray indicates undefined correlation.")
save(pl.module_changes(groups["ctrl"],groups["stim"],modules),"modules","Stimulated minus control for three manually specified gene sets. Activity uses mean log-normalized expression.")
tfs=["SPI1","CEBPB","STAT1","IRF1","IRF7","NFKB1"]
edges=pd.concat([grnboost_targets(obj,regulators=tfs,targets=[seed],random_state=17).assign(condition=label)
                 for label,obj in groups.items()])
edges=edges.merge(hits[["group","gene","r"]],left_on=["condition","TF"],right_on=["group","gene"],validate="one_to_one")
save(pl.regulators(edges,seed),"regulators","TF ranks are relative to the six candidates fit in each condition. Pearson r has its own axis.")
evidence=edges.pivot(index="TF",columns="condition",values=["importance","r"])
evidence.columns=[" ".join(c) for c in evidence.columns]
evidence["Binding"]=np.nan
save(pl.evidence(evidence),"evidence","Column colors scale separately. No binding measurements were supplied for this example.")
with TemporaryDirectory() as temp:
    images={}
    extra=pd.concat([grnboost_targets(obj,regulators=tfs,targets=["IRF1"],random_state=17).assign(condition=label)
                     for label,obj in groups.items()])
    network_edges=pd.concat([edges,extra],ignore_index=True)
    for row in network_edges.itertuples():
        fig=pl.pair(groups[row.condition],row.TF,row.target)
        dest=Path(temp)/f"{row.condition}-{row.TF}-{row.target}.png"
        fig.savefig(dest,dpi=95)
        plt.close(fig)
        images[row.condition,row.TF,row.target]=dest
    (out/"network.html").write_text(pl.neighborhood(network_edges,seed,hops=2,pair_images=images))
body="".join(f'<figure><img alt="{name}" src="{name}.png"><figcaption>{caption}</figcaption></figure>' for name,caption in panels)
(out/"index.html").write_text('<!doctype html><meta charset=utf-8><title>Kang gene networks</title><style>body{max-width:1000px;margin:2em auto;font:16px system-ui}figure{margin:3em 0}img{max-width:100%}</style><h1>SLC11A1 in Kang monocytes</h1><a href="network.html">Explore candidate regulators by condition</a>'+body)
