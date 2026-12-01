import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from gene_partners import pl


def test_pair_bars_and_preservation_order():
    x = np.array([[0,0,1],[1,0,1],[0,2,0],[1,2,0],[1,1,2]])
    a = ad.AnnData(sparse.csr_matrix(x))
    fig = pl.pair(a,"0","1")
    np.testing.assert_allclose([bar.get_width() for bar in fig.axes[1].patches],[.2,.2,.2,.4])
    plt.close(fig)
    fig = pl.module_preservation(a,a,["2","1","0"])
    np.testing.assert_array_equal(fig.axes[0].images[0].get_array(),fig.axes[1].images[0].get_array())
    np.testing.assert_allclose(fig.axes[2].images[0].get_array(),0)
    plt.close(fig)


def test_two_hops():
    edges = pd.DataFrame({"TF":["A","B"],"target":["C","A"],"importance":[1,2]})
    assert r"B \u2192 A" in pl.neighborhood(edges,"C",hops=2)
    assert r"B \u2192 A" not in pl.neighborhood(edges,"C",hops=1)
