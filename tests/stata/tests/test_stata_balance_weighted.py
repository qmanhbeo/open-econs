"""Stata parity tests for weighted covariate balance.

Weight convention (pstest-style):
  treated = PSM weight (1), control ~ Unif[0.5, 2.5], seed 20240711.

Every reference value was produced by real Stata commands inside
``balance_weighted.do``:
  - ``summarize [iw=w]`` for weighted means and variances
  - ``regress [iw=w]`` for weighted OLS t-stats and p-values
  - scalar arithmetic from those Stata-produced numbers for SMD and VR

The SMD is stored as a raw ratio (not pstest's ×100 %-bias).  The test
compares raw computed values to Stata, not the rounded DataFrame output.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest

from verimetrics.models.causal.balance import (
    _wls_t,
    _wmean,
    _wvar_iw,
    balance,
)

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

S = read_stata("balance_weighted")

_COMMON_COLS = [
    "Variable",
    "Treated Mean",
    "Control Mean",
    "Difference",
    "Treated Std",
    "Control Std",
]
_TEST_COLS = ["t-statistic", "P>|t|"]


@pytest.mark.parametrize("var", ["x1", "x2"])
def test_weighted_stats(df_balance_weighted, var):
    """Weighted means, SMD, VR, and WLS t-test vs Stata [iw=w] fixture."""
    df = df_balance_weighted
    w = df["w"].values
    is_treat = df["t"].values == 1.0
    t_vals = df.loc[is_treat, var].values
    c_vals = df.loc[~is_treat, var].values
    t_w, c_w = w[is_treat], w[~is_treat]

    diff = _wmean(t_vals, t_w) - _wmean(c_vals, c_w)
    smd = diff / np.sqrt((np.var(t_vals, ddof=1) + np.var(c_vals, ddof=1)) / 2)
    vr = _wvar_iw(t_vals, t_w) / _wvar_iw(c_vals, c_w)

    not_nan = ~df[var].isna().values
    tstat, pval = _wls_t(
        df["t"].values[not_nan].astype(float),
        df[var].values[not_nan],
        w[not_nan],
    )

    npt.assert_allclose([diff, smd, vr, tstat],
                        [S[f"diff_{var}"], S[f"smd_{var}"], S[f"vr_{var}"], S[f"tstat_{var}"]],
                        rtol=1e-6)
    npt.assert_allclose(pval, S[f"pval_{var}"], atol=1e-12)


def test_balance_wrapper_weighted_and_unweighted(df_balance_weighted):
    """balance(): weighted output columns/order and rounded values (4dp, so
    within 1e-3 of the raw Stata ref); weights=None drops SMD / Variance Ratio."""
    result = balance(df_balance_weighted, treatment="t", covariates=["x1", "x2"], weights="w")
    assert result.columns.tolist() == [*_COMMON_COLS, "SMD", "Variance Ratio", *_TEST_COLS]
    assert list(result["Variable"]) == ["x1", "x2"]
    for var in ["x1", "x2"]:
        row = result[result["Variable"] == var].iloc[0]
        npt.assert_allclose(row["Difference"], S[f"diff_{var}"], atol=1e-3)
        npt.assert_allclose(row["SMD"], S[f"smd_{var}"], atol=1e-3)
        npt.assert_allclose(row["Variance Ratio"], S[f"vr_{var}"], atol=1e-3)

    unweighted = balance(df_balance_weighted, treatment="t", covariates=["x1", "x2"],
                         weights=None)
    assert unweighted.columns.tolist() == [*_COMMON_COLS, *_TEST_COLS]
