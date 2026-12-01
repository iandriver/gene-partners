"""Multi-seed Pearson search over cells of one AnnData object."""
import numpy as np
import pandas as pd
from scipy import sparse


def _moments(x, j):
    """Block means, centered sums of squares, seed cross-products, and nonzeros."""
    n = x.shape[0]
    if sparse.issparse(x):
        x = sparse.csc_matrix(x, dtype=float, copy=True)
        x.sum_duplicates()
        x.eliminate_zeros()
        if not np.isfinite(x.data).all():
            raise ValueError("Expression contains nonfinite values")
        counts = np.diff(x.indptr)
        # A stored value serves as origin for fully populated columns. This
        # keeps even large constant offsets out of the variance calculation.
        origin = np.zeros(x.shape[1])
        full = counts == n
        origin[full] = x.data[x.indptr[:-1][full]]
        x.data -= np.repeat(origin, counts)
        mean = np.asarray(x.sum(axis=0)).ravel() / n
        seed = x[:, j].toarray() - mean[j]
        cross = np.asarray(x.T @ seed) - mean[:, None] * seed.sum(axis=0)
        x.data -= np.repeat(mean, counts)
        squares = np.asarray(x.power(2).sum(axis=0)).ravel() + (n-counts)*mean**2
        return origin + mean, squares, cross, counts
    x = np.array(x, dtype=float, copy=True)
    if not np.isfinite(x).all():
        raise ValueError("Expression contains nonfinite values")
    counts = np.count_nonzero(x, axis=0)
    origin = x[0].copy()
    x -= origin
    mean = x.mean(axis=0)
    x -= mean
    return origin + mean, np.einsum("ij,ij->j", x, x), x.T @ x[:, j], counts


def gene_partners(adata, gene, *, layer=None, groupby=None):
    """Rank signed Pearson r descending per observed group; ties follow var_names.

    Gene identifies a var_name. Missing group labels are excluded. Constant
    columns and singleton groups yield NaN. Zeros are included as observed.
    """
    if not adata.var_names.is_unique:
        raise ValueError("gene_partners requires unique var_names")
    seeds = [gene] if isinstance(gene, str) else list(gene)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply unique seed genes")
    j = np.array([adata.var_names.get_loc(name) for name in seeds])
    labels = (np.zeros(adata.n_obs, dtype=int) if groupby is None
              else pd.factorize(adata.obs[groupby], sort=False)[0])
    names = None if groupby is None else adata.obs[groupby].dropna().unique()
    state = {}
    # AnnData disallows nested backed views. Resolve its existing selection
    # once, then read ascending source rows (also required by h5py).
    source = adata
    source_rows = source_cols = None
    if adata.is_view and adata.isbacked:
        source = adata._adata_ref
        source_rows = np.arange(source.n_obs)[adata._oidx]
        source_cols = np.arange(source.n_vars)[adata._vidx]
    matrix = source.X if layer is None else source.layers[layer]
    if matrix is None:
        raise ValueError("The selected expression matrix is missing")
    block_rows = max(1, min(1024, 1_000_000 // source.n_vars))
    for start in range(0, adata.n_obs, block_rows):
        rows = slice(start, start + block_rows)
        if source_rows is None:
            block = matrix[rows]
        else:
            unique, restore = np.unique(source_rows[rows], return_inverse=True)
            block = matrix[unique, :][:, source_cols][restore]
        codes = labels[rows]
        for code in np.unique(codes[codes >= 0]):
            subset = block[codes == code]
            n = subset.shape[0]
            mean, ss, cross, counts = _moments(subset, j)
            if code in state:
                old_n, old_mean, old_ss, old_cross, old_counts = state[code]
                delta = mean - old_mean
                weight = n * old_n / (n + old_n)
                cross += old_cross + weight * delta[:, None] * delta[j]
                ss += old_ss + weight * delta**2
                mean = old_mean + delta * (n / (n + old_n))
                counts += old_counts
                n += old_n
            state[code] = n, mean, ss, cross, counts
    frames = []
    columns = (["group"] if groupby is not None else []) + ["seed","gene","r","n_cells","fraction_nonzero"]
    for code in sorted(state):
        n, _, ss, cross, counts = state[code]
        for k, name in enumerate(seeds):
            denom = np.sqrt(ss) * np.sqrt(ss[j[k]])
            r = np.divide(cross[:, k], denom, out=np.full_like(ss, np.nan), where=denom > 0)
            frame = pd.DataFrame(dict(seed=name, gene=adata.var_names, r=np.clip(r,-1,1),
                                      n_cells=n, fraction_nonzero=counts/n))
            if names is not None:
                frame["group"] = names[code]
            frames.append(frame.loc[frame.gene != name, columns].sort_values("r", ascending=False, kind="stable"))
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    result.attrs.update(seed=gene, layer=layer, groupby=groupby)
    return result
