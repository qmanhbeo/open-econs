"""R parity for ``ols``: weights, no intercept, and HC0/HC2/HC3.

Found while replicating Autor, Dorn and Hanson (2013).  Up to 2.0.2 weights
were ignored with HAC and two-way clustered errors, R-squared was wrong with
weights or without an intercept, and HC0, HC2 and HC3 carried an extra N/(N-K).
Reference: ``lm`` and ``sandwich``.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..r_runner import read_r

pytestmark = pytest.mark.r

R = read_r("ols_weights")
MODELS = {  # formula, weights
    "plain": ("y ~ w + x", None),
    "weighted": ("y ~ w + x", "wt"),
    "no_constant": ("y ~ 0 + w + x", None),
    "one_regressor": ("y ~ 0 + x", None),
    "all_dummies": ("y ~ 0 + C(g) + x", None),
    "no_constant_weighted": ("y ~ 0 + w + x", "wt"),
}
COVS = {
    "iid": {"vcov": "iid"},
    "hc0": {"vcov": "HC0"},
    "hc1": {"vcov": "HC1"},
    "hc2": {"vcov": "HC2"},
    "hc3": {"vcov": "HC3"},
    "cluster": {"cluster": "id"},
    "twoway": {"cluster": ["id", "cl"]},
    "hac": {"vcov": "HAC", "lags": 2, "time": "t"},
}


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    from ..r_runner import R_INPUTS_DIR

    d = pd.read_csv(R_INPUTS_DIR / "iv_formula_input.csv").dropna().reset_index(drop=True)
    t = np.arange(1, len(d) + 1)
    return d.assign(wt=np.exp(d["v"]), t=t, cl=t % 23)


@pytest.mark.parametrize("cov", COVS)
@pytest.mark.parametrize("model", MODELS)
def test_ols_matches_lm(df, model, cov):
    formula, weights = MODELS[model]
    want = R[model]
    r = vm.ols(formula, df, weights=weights, **COVS[cov])
    npt.assert_allclose(r.coefficients, want["coef"], rtol=0, atol=1e-6)
    npt.assert_allclose(r.std_errors, want["se"][cov], rtol=0, atol=1e-6)
    npt.assert_allclose(
        [r.r_squared, r.adj_r_squared, r.llf], [want["r2"], want["adj_r2"], want["llf"]],
        rtol=0, atol=1e-6)
    npt.assert_allclose(r.residuals, want["residuals"], rtol=0, atol=1e-6)
    if cov == "iid":
        npt.assert_allclose(r.f_statistic, want["f"], rtol=1e-8)


def test_zero_and_missing_weights_are_dropped(df):
    part = df.assign(wt=df["wt"].where(df.index >= 20, 0.0))
    part.loc[30, "wt"] = np.nan
    with pytest.warns(vm.RowsDroppedWarning, match="21 of 397"):
        r = vm.ols("y ~ w + x", part, weights="wt")
    assert (r.nobs, r.n_dropped) == (376, 21)
    used = part[part["wt"] > 0]
    pd.testing.assert_frame_equal(r.tidy(), vm.ols("y ~ w + x", used, weights="wt").tidy())
