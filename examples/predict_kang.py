"""Compare predictors and refit without VIM or IFIT1 in the Kang monocytes."""
from pathlib import Path
import anndata as ad
from gene_partners import predict_targets

root=Path(__file__).resolve().parent
adata=ad.read_h5ad(root/"kang.h5ad")
adata.var_names=adata.var.symbol.astype(str)
adata.var_names_make_unique()
result=predict_targets(adata,
    predictors=["SPI1","CEBPB","STAT1","IRF1","IRF7","NFKB1","VIM","LYZ","VCAN","S100A8","S100A9","IFIT1"],
    targets=["SLC11A1","ISG15","CD74"], holdout="donor", groupby="condition",
    models=["linear","ridge","xgboost","grnboost2"], drop=["VIM","IFIT1"])
for name,table in [("scores",result.scores),("summary",result.summary),("ablations",result.ablations)]:
    table.to_csv(root/"non-tf-results"/f"prediction-{name}.csv",index=False)
