"""Numerical checks not already pinned by the Stata OLS parity suite.

Coefficients, SEs (nonrobust/HC1/cluster), R^2, adj. R^2, F, df_resid, nobs and
confidence intervals are pinned against Stata in
``tests/stata/tests/test_stata_ols.py``; here we only cross-check the derived
t-statistics and p-values against statsmodels, plus a hand-verifiable Oaxaca
decomposition.
"""

import numpy.testing as npt
import pandas as pd
import statsmodels.api as sm

import open_econs as oe


def test_ols_t_stats_and_p_values_match_statsmodels(df_ols):
    X = sm.add_constant(df_ols[["education", "age"]])
    sm_r = sm.OLS(df_ols["income"], X).fit(cov_type="nonrobust")
    oe_r = oe.ols("income ~ education + age", data=df_ols, cov_type="nonrobust")
    npt.assert_allclose(oe_r.t_stats.values, sm_r.tvalues, rtol=1e-8)
    npt.assert_allclose(oe_r.p_values.values, sm_r.pvalues, rtol=1e-6)


def test_oaxaca_hand_calculated_two_fold():
    # Group A (g=0): y = [2, 4], x = [1, 3] -> beta_A = [1, 1]
    # Group B (g=1): y = [6, 8], x = [5, 7] -> beta_B = [1, 1]
    # Pooled y ~ 1 + x + g gives [1, 1, 0]; identical slopes, so the whole
    # gap of 7 - 3 = 4 is explained and nothing is unexplained.
    df = pd.DataFrame({
        "y": [2.0, 4.0, 6.0, 8.0],
        "x": [1.0, 3.0, 5.0, 7.0],
        "g": [0.0, 0.0, 1.0, 1.0],
    })
    d = oe.oaxaca("y ~ x + g", data=df, by="g", decomposition_type="two-fold")
    assert abs(d.explained - 4.0) < 1e-10
    assert abs(d.unexplained - 0.0) < 1e-10
    assert abs(d.total_gap - 4.0) < 1e-10
