import numpy as np
from scipy import sparse


def _matrix(adata, genes, layer):
    genes = list(genes)
    # Two-stage selection preserves requested order for backed HDF5 arrays.
    loc = adata.var_names.get_indexer(genes)
    if (loc < 0).any() or len(set(genes)) != len(genes):
        raise ValueError("Supply distinct genes present in var_names")
    order = np.argsort(loc)
    view = adata[:, loc[order]]
    x = view.X if layer is None else view.layers[layer]
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    return x[:, np.argsort(order)]
