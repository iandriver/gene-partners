import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from gene_partners import gene_partners, paired_change, bigsur_partners, grnboost_targets

def fixture():
    x = np.random.default_rng(42).poisson(2,size=(2400,9)).astype(float)
    a = ad.AnnData(sparse.csr_matrix(np.log1p(x)))
    a.layers["counts"] = sparse.csr_matrix(x)
    a.obs["donor"] = np.arange(len(x)) % 3
    a.obs["condition"] = np.where(np.arange(len(x))%2,"stim","ctrl")
    return a,x

@pytest.mark.parametrize("storage",["dense","sparse","backed"])
def test_multiseed(tmp_path,storage):
    a,x = fixture()
    if storage=="backed":
        p=tmp_path/"fixture.h5ad"
        a.write_h5ad(p)
        a=ad.read_h5ad(p,backed="r")
    if storage=="dense":
        a.X = a.X.toarray()
    for groupby in (None,"donor"):
        table=gene_partners(a,["0","2"],groupby=groupby)
        for seed in ["0","2"]:
            for donor in ([None] if groupby is None else [0,1,2]):
                rows = np.arange(len(x)) if donor is None else np.flatnonzero(a.obs.donor==donor)
                t=table[table.seed==seed]
                if donor is not None: t=t[t.group==donor]
                ref=np.corrcoef(np.log1p(x[rows]).T)[int(seed)]
                np.testing.assert_allclose(t.r,ref[t.gene.astype(int)],atol=1e-12)
    if storage=="backed": a.file.close()

def test_paired():
    a,x=fixture()
    summary, pairs=paired_change(a,"0",condition="condition",donor="donor",control="ctrl",treated="stim")
    expected=[]
    for d in range(3):
        z=np.log1p(x[a.obs.donor==d])
        stim=a.obs.condition[a.obs.donor==d]=="stim"
        expected.append(np.corrcoef(z[stim].T)[0,1]-np.corrcoef(z[~stim].T)[0,1])
    np.testing.assert_allclose(summary.set_index("gene").loc["1","median_delta"],np.median(expected))
    assert summary.n_pairs.eq(3).all()

def test_bigsur():
    from BigSur.preprocessing import calculate_residuals, calculate_mcfano
    from BigSur.correlation_coefficient_functions import calculate_mcPCCs
    a,x=fixture()
    _,_,z,n,_=calculate_residuals(.5,a.layers["counts"],x.sum(axis=0))
    ref=calculate_mcPCCs(n,calculate_mcfano(z,n),z)[0]
    t=bigsur_partners(a,"0",cv=.5)
    np.testing.assert_allclose(t.mcPCC,ref[t.gene.astype(int)],atol=1e-12)
    with pytest.raises(ValueError):
        bigsur_partners(a,"0",layer=None,cv=.5)

def test_arboreto():
    from arboreto.core import infer_partial_network,SGBM_KWARGS
    a,x=fixture()
    a=a[:300]
    genes=["0","1","2"]
    ref=infer_partial_network("GBM",SGBM_KWARGS,np.log1p(x[:300,:3]),genes,"0",np.log1p(x[:300,0]),seed=17)
    observed=grnboost_targets(a,regulators=genes,targets=["0"],random_state=17)
    assert len(ref)>0
    pd.testing.assert_frame_equal(observed.reset_index(drop=True),ref.reset_index(drop=True))


def test_predictive_network_non_tf():
    from gene_partners import predictive_network
    a,_=fixture()
    kw=dict(predictors=["0","1","2"],targets=["0","1"],random_state=17)
    edges=predictive_network(a[:300],**kw)
    assert set(edges.target)=={"0","1"}
    assert (edges.source!=edges.target).all()
    pd.testing.assert_frame_equal(edges,predictive_network(a[:300],**kw))
