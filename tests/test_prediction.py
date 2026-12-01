import anndata as ad
import numpy as np
import pandas as pd
import pytest

from gene_partners import predict_targets


def test_prediction_fold_and_drop():
    x = np.tile([0., 1., 2., 3.], 3)
    z = np.tile([1., 0., 0., 1.], 3)
    y = 2*x + z
    y[-4:] = 10*z[-4:]
    panel = np.column_stack((y, z, x))
    a = ad.AnnData(np.zeros_like(panel))
    a.var_names = ["y", "z", "x"]
    a.layers["expr"] = panel
    a.obs["donor"] = np.repeat(["a", "b", "c"], 4)
    result = predict_targets(a, predictors=["y", "x", "z"], targets="y",
                             holdout="donor", layer="expr", models="linear", drop="z")
    fold = result.scores.set_index("held_out").loc["c"]
    assert fold.single_gene == "x"
    denom = np.sum((y[-4:] - y[:-4].mean())**2)
    expected = 1 - np.sum((y[-4:] - (2*x[-4:] + z[-4:]))**2)/denom
    assert fold.r2 == pytest.approx(expected)
    reduced = result.ablations.set_index("held_out").loc["c"]
    assert reduced.without_r2 == pytest.approx(fold.single_r2)
    assert reduced.loss_r2 == pytest.approx(fold.gain)
    a.obs.iloc[0, 0] = pd.NA
    with pytest.raises(ValueError, match="Missing split labels"):
        predict_targets(a, predictors="x", targets="y", holdout="donor")
