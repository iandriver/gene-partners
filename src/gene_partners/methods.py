import numpy as np
import pandas as pd
from scipy import sparse
from .pearson import gene_partners


def paired_change(adata, gene, *, condition, donor, control, treated, layer=None):
    """Return median paired changes and each complete donor pair's two correlations."""
    if control == treated:
        raise ValueError("Choose distinct conditions")
    tables = []
    for level, column in [(control, "r_control"), (treated, "r_treated")]:
        rows = adata.obs[condition].eq(level).fillna(False).to_numpy(dtype=bool)
        if not rows.any():
            raise ValueError(f"No observations for {level!r}")
        t = gene_partners(adata[rows], gene, groupby=donor, layer=layer)
        tables.append(t.rename(columns={"group":"donor","r":column})[["seed","gene","donor",column]])
    pairs = tables[0].merge(tables[1], on=["seed","gene","donor"], validate="one_to_one")
    pairs["delta_r"] = pairs.r_treated - pairs.r_control
    summary = pairs.groupby(["seed","gene"]).delta_r.agg(median_delta="median", n_pairs="count")
    return summary.reset_index().sort_values("median_delta",ascending=False), pairs


def bigsur_partners(adata, seed, *, layer="counts", cv):
    """BigSur modified corrected Pearson scores using a supplied biological CV.

    Computes coefficients only. Library sizes use every feature in the given layer.
    Exclude zero-depth cells before calling.
    """
    if not adata.var_names.is_unique or not np.isfinite(cv) or cv < 0:
        raise ValueError("Require unique gene IDs and a finite, nonnegative CV")
    j = adata.var_names.get_loc(seed)
    x = adata.X if layer is None else adata.layers[layer]
    def blocks():
        step = max(1, min(1024, 1_000_000 // adata.n_vars))
        for i in range(0,adata.n_obs,step):
            a = x[i:i+step]
            yield np.asarray(a.toarray() if sparse.issparse(a) else a, dtype=float)
    totals = np.zeros(adata.n_vars)
    for a in blocks():
        if not np.isfinite(a).all() or (a<0).any() or (a!=np.floor(a)).any() or (a.sum(axis=1)==0).any():
            raise ValueError("Require raw integer counts and positive cell depths")
        totals += a.sum(axis=0)
    if not totals[j]:
        raise ValueError("Seed has zero counts")
    fractions = totals / totals.sum()
    ss = np.zeros_like(totals)
    cross = np.zeros_like(totals)
    for a in blocks():
        expected = a.sum(axis=1)[:,None]*fractions
        sd = np.sqrt(expected*(1+cv**2*expected))
        z = np.divide(a-expected,sd,out=np.zeros_like(a),where=sd>0)
        ss += np.einsum("ij,ij->j",z,z)
        cross += z.T @ z[:,j]
    denom = np.sqrt(ss)*np.sqrt(ss[j])
    score = np.divide(cross,denom,out=np.full_like(ss,np.nan),where=denom>0)
    table = pd.DataFrame({"seed":seed,"gene":adata.var_names,"mcPCC":score})
    return table.loc[table.gene!=seed].sort_values("mcPCC",ascending=False,kind="stable")


def grnboost_targets(adata, *, regulators, targets, layer=None, random_state=0):
    """Return Arboreto GRNBoost2 importance for specified regulator and target lists."""
    from arboreto.core import SGBM_KWARGS, fit_model, to_links_df, EARLY_STOP_WINDOW_LENGTH
    if not adata.var_names.is_unique:
        raise ValueError("Require unique gene IDs")
    def columns(names):
        names = list(names)
        if not names or len(set(names)) != len(names):
            raise ValueError("Supply a nonempty list of unique genes")
        view = adata[:,names]
        block = view.X if layer is None else view.layers[layer]
        return names, block.toarray() if sparse.issparse(block) else np.asarray(block)
    names, predictors = columns(regulators)
    target_names, responses = columns(targets)
    edges = []
    for k,target in enumerate(target_names):
        keep = [i for i,g in enumerate(names) if g!=target]
        if not keep or np.ptp(responses[:,k])==0:
            continue
        model = fit_model("GBM",SGBM_KWARGS,predictors[:,keep],responses[:,k],
                          EARLY_STOP_WINDOW_LENGTH,random_state)
        edges.append(to_links_df("GBM",SGBM_KWARGS,model,[names[i] for i in keep],target))
    if not edges:
        return pd.DataFrame(columns=["TF","target","importance"])
    return pd.concat(edges,ignore_index=True).sort_values(["target","importance"],ascending=[True,False])


def predictive_network(adata, *, predictors, targets, layer=None, random_state=0):
    """Fit target-wise GRNBoost2 with arbitrary predictor genes. Excludes self edges.

    The source column identifies the model input. Importance is unsigned.
    """
    edges = grnboost_targets(adata, regulators=predictors, targets=targets,
                             layer=layer, random_state=random_state)
    return edges.rename(columns={"TF": "source"})
