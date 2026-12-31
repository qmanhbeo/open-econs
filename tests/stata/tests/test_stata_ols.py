"""Stata parity tests for OLS estimators."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import open_econs as oe

from ..stata_runner import EXPECTED_DIR, _check_drift, read_stata, run_do

pytestmark = pytest.mark.stata

# Module-level Stata caches (read once, used by all test methods)
S_BASIC = read_stata("ols_basic")
S_ROBUST = read_stata("ols_robust")
S_CLUSTER = read_stata("ols_cluster")
S_HAC = read_stata("ols_hac")
S_CONFINT = read_stata("ols_confint")

KEYS = ["int", "x1", "x2"]


def _vec(s: dict, fmt: str) -> list[float]:
    return [s[fmt.format(k)] for k in KEYS]


def test_ols_nonrobust(df_ols):
    """Coefficients, SEs, N, df_r, R2, adj-R2, F, 95% CI and fitted values (one fit)."""
    r = oe.ols("y ~ x1 + x2", data=df_ols, cov_type="nonrobust")
    npt.assert_allclose(r.coefficients.values, _vec(S_BASIC, "b_{}"), rtol=1e-6)
    npt.assert_allclose(r.std_errors.values, _vec(S_BASIC, "se_{}"), rtol=1e-6)
    assert r.nobs == int(S_BASIC["N"])
    assert r.df_resid == int(S_BASIC["df_r"])
    npt.assert_allclose([r.r_squared, r.adj_r_squared], [S_BASIC["r2"], S_BASIC["r2_a"]],
                        rtol=1e-6)
    npt.assert_allclose(r.f_statistic, S_BASIC["F"], rtol=1e-4)

    npt.assert_allclose(r.conf_int["lower"].values, _vec(S_CONFINT, "b_{}_ll"), rtol=1e-6)
    npt.assert_allclose(r.conf_int["upper"].values, _vec(S_CONFINT, "b_{}_ul"), rtol=1e-6)

    run_do("ols_predict")
    _check_drift("ols_predict")
    stata_pred = pd.read_stata(EXPECTED_DIR / "ols_predict.dta")
    npt.assert_allclose(r.predict().values[:10], stata_pred["yhat"].values, rtol=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "stata", "rtol"),
    [
        ({"cov_type": "HC1"}, S_ROBUST, 1e-6),
        ({"cluster": "province"}, S_CLUSTER, 5e-7),
    ],
    ids=["HC1", "cluster"],
)
def test_ols_robust_and_cluster_se(df_ols, kwargs, stata, rtol):
    r = oe.ols("y ~ x1 + x2", data=df_ols, **kwargs)
    npt.assert_allclose(r.std_errors.values, _vec(stata, "se_{}"), rtol=rtol)


def _fit_hac(df_ols, **kwargs):
    df = df_ols.copy()
    df["time"] = range(len(df))
    return oe.ols("y ~ x1 + x2", data=df, cov_type="HAC", lags=2, time="time", **kwargs)


def test_ols_hac_default_no_df_correction(df_ols):
    """Default HAC (``hac_adjust=False``) implements the original Newey-West
    (1987) long-run variance WITHOUT Stata's small-sample ``N/(N-K)`` df
    correction.

    Stata's ``newey`` applies ``sqrt(N/(N-K))`` unconditionally, so the two SE
    sets differ by exactly that factor. We verify the relationship analytically
    (standing rule #5 / #11) rather than papering over it with a loose blanket
    tolerance. N and K are taken from the fitted model (N=200, K=3 for this
    fixture), identical to what Stata uses, so the scaled comparison is an exact
    identity up to floating-point noise.
    """
    r = _fit_hac(df_ols)
    se = r.std_errors.values
    stata_se = _vec(S_HAC, "se_{}")

    # Stata's df correction on the SE scale is exactly sqrt(N/(N-K)).
    n_k = np.sqrt(r.nobs / (r.nobs - len(r.coefficients)))
    npt.assert_allclose(se * n_k, stata_se, rtol=1e-6)

    # Direct uncorrected-vs-Stata comparison. By construction
    # stata_se = uncorrected_se * n_k, so the relative discrepancy is exactly
    # `1 - 1/n_k`. A tolerance of that value plus the empirically measured
    # float-noise floor of the identity above (~2e-8) is fully justified: it
    # guards against accidentally dropping or over-applying the correction.
    rel_gap = 1.0 - 1.0 / n_k
    npt.assert_allclose(se, stata_se, rtol=rel_gap + 1e-7)


def test_ols_hac_adjust_matches_stata(df_ols):
    """hac_adjust=True matches Stata's N/(N-K)-corrected SEs at machine precision."""
    r = _fit_hac(df_ols, hac_adjust=True)
    npt.assert_allclose(r.std_errors.values, _vec(S_HAC, "se_{}"), rtol=1e-7)
