"""Held-out target prediction on user-specified gene panels."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from ._matrix import _matrix


@dataclass
class PredictionResult:
    scores: pd.DataFrame
    ablations: pd.DataFrame

    @property
    def summary(self):
        """Fold medians; gains are paired within the held-out group."""
        return self.scores.groupby(["condition","target","model"], sort=False).agg(
            median_r2=("r2","median"), median_single_r2=("single_r2","median"),
            median_gain=("gain","median"), defined_folds=("gain","count")
        ).reset_index()


def _names(values):
    names = [values] if isinstance(values,str) else list(values)
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected a nonempty sequence of unique names")
    return names


def _fit_predict(name, x, y, test, seed):
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if not x.shape[1] or np.ptp(y)==0 or not np.any(np.ptp(x,axis=0)):
        return np.full(len(test),y.mean())
    if name == "linear":
        model = LinearRegression()
    elif name == "ridge":
        model = make_pipeline(StandardScaler(),Ridge(alpha=100))
    elif name == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=100,max_depth=2,learning_rate=.03,
                              objective="reg:squarederror",n_jobs=1,random_state=seed)
    else:
        from arboreto.core import fit_model,SGBM_KWARGS,EARLY_STOP_WINDOW_LENGTH
        return fit_model("GBM",SGBM_KWARGS,x,y,EARLY_STOP_WINDOW_LENGTH,seed).predict(test)
    return model.fit(x,y).predict(test)


def _score(y, pred, null_error):
    return 1-np.square(y-pred).sum()/null_error if null_error else np.nan


def predict_targets(adata, *, predictors, targets, holdout, groupby=None, layer=None,
                    models=("linear","ridge"), drop=None, random_state=17):
    """Leave each obs[holdout] group out in turn, separately within obs[groupby].

    The single-gene baseline uses maximum absolute training Pearson correlation.
    Each ablation removes one predictor and refits the full model on the same
    training cells. Positive loss_r2 means that removing the gene hurt prediction.
    Use drop=True for all predictors, or pass selected names.
    """
    predictors,targets,models = map(_names,(predictors,targets,models))
    if set(models)-{"linear","ridge","xgboost","grnboost2"}:
        raise ValueError("Choose linear, ridge, xgboost, or grnboost2")
    drops = predictors if drop is True else ([] if drop is None or drop is False else _names(drop))
    if set(drops)-set(predictors):
        raise ValueError("Each dropped gene must belong to predictors")
    names=list(dict.fromkeys(predictors+targets))
    matrix=_matrix(adata,names,layer).astype(float,copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError("The selected expression panel contains nonfinite values")
    groups=adata.obs[holdout]
    condition=adata.obs[groupby] if groupby is not None else pd.Series("all",index=adata.obs_names)
    if groups.isna().any() or condition.isna().any():
        raise ValueError("Missing split labels; subset to labeled cells first")
    scores,ablations=[],[]
    for label in condition.unique():
        rows=(condition==label).to_numpy()
        donors=groups[rows].to_numpy()
        if len(pd.unique(donors))<2:
            raise ValueError(f"Need at least two holdout groups in {label!r}")
        block=matrix[rows]
        for target in targets:
            panel=[gene for gene in predictors if gene!=target]
            if not panel:
                raise ValueError(f"No predictors after excluding target {target!r}")
            x=block[:,[names.index(g) for g in panel]]
            y=block[:,names.index(target)]
            for donor in pd.unique(donors):
                test=donors==donor
                train_x,test_x=x[~test],x[test]
                train_y,test_y=y[~test],y[test]
                yc=train_y-train_y.mean()
                xc=train_x-train_x.mean(axis=0)
                norms=np.linalg.norm(xc,axis=0)
                # ||yc|| is common to all candidate correlations.
                strength=np.divide(abs(xc.T@yc),norms,out=np.zeros_like(norms),where=norms>0)
                j=int(np.argmax(strength))
                baseline=_fit_predict("linear",train_x[:,[j]],train_y,test_x[:,[j]],random_state)
                null_error=np.square(test_y-train_y.mean()).sum()
                single=_score(test_y,baseline,null_error)
                for model in models:
                    pred=_fit_predict(model,train_x,train_y,test_x,random_state)
                    full=_score(test_y,pred,null_error)
                    key=(label,target,model,donor)
                    scores.append((*key,len(train_y),len(test_y),panel[j] if strength[j]>0 else None,
                                   single,full,full-single))
                    for gene in drops:
                        if gene in panel:
                            keep=[g!=gene for g in panel]
                            reduced=_fit_predict(model,train_x[:,keep],train_y,test_x[:,keep],random_state)
                            without=_score(test_y,reduced,null_error)
                            ablations.append((*key,gene,full,without,full-without))
    keys=["condition","target","model","held_out"]
    return PredictionResult(
        pd.DataFrame(scores,columns=keys+["n_train","n_test","single_gene","single_r2","r2","gain"]),
        pd.DataFrame(ablations,columns=keys+["removed","full_r2","without_r2","loss_r2"]))
