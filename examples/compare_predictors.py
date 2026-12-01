"""Compare fixed model settings on the same Kang donor folds as non_tf_network.py."""
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from arboreto.core import fit_model, SGBM_KWARGS, EARLY_STOP_WINDOW_LENGTH

root=Path(__file__).resolve().parent
a=ad.read_h5ad(root/"kang.h5ad")
a.var_names=a.var.symbol.astype(str)
a.var_names_make_unique()
genes=["SPI1","CEBPB","STAT1","IRF1","IRF7","NFKB1","VIM","LYZ","VCAN","S100A8","S100A9","IFIT1"]
rows=[]
for condition,indices in a.obs.groupby("condition",observed=True).indices.items():
    cells=a[indices]
    donors=cells.obs.donor.to_numpy()
    x=cells[:,genes].X.toarray()
    for target in ["SLC11A1","ISG15","CD74"]:
        y=cells[:,target].X.toarray().ravel()
        for donor in np.unique(donors):
            test=donors==donor
            X,Y=x[~test],y[~test]
            r=np.corrcoef(X.T,Y)[-1,:-1]
            j=np.nanargmax(abs(r))
            one=LinearRegression().fit(X[:,[j]],Y)
            np.testing.assert_allclose(one.score(X[:,[j]],Y),r[j]**2,atol=1e-12)
            preds={"one":one.predict(x[test][:,[j]])}
            for name,model in [
                ("OLS",LinearRegression()),("ridge",make_pipeline(StandardScaler(),Ridge(alpha=100))),
                ("XGB",XGBRegressor(n_estimators=100,max_depth=2,learning_rate=.03,objective="reg:squarederror",n_jobs=1,random_state=17))]:
                preds[name]=model.fit(X,Y).predict(x[test])
            preds["GRNBoost2"]=fit_model("GBM",SGBM_KWARGS,X,Y,EARLY_STOP_WINDOW_LENGTH,17).predict(x[test])
            for name,pred in preds.items():
                score=1-np.sum((y[test]-pred)**2)/np.sum((y[test]-Y.mean())**2)
                rows.append((condition,target,donor,name,score,genes[j]))
f=pd.DataFrame(rows,columns=["condition","target","donor","model","predictive_R2","training_top_gene"])
f.to_csv(root/"non-tf-results"/"model-comparison.csv",index=False)
print(f.pivot_table(index=["condition","target"],columns="model",values="predictive_R2",aggfunc="median").round(4))
