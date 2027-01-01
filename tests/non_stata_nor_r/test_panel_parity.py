"""Numerical parity tests for the panel-data engine on paths the Stata parity
suite (``tests/stata/tests/test_stata_panel.py``) does not pin:

- FE on an unbalanced panel -> linearmodels PanelOLS (entity + time effects)
- pooled OLS default (cluster-by-entity) SEs -> statsmodels cluster OLS
- Driscoll-Kraay default-bandwidth SEs -> linearmodels PooledOLS kernel

Balanced FE / RE / pooled-nonrobust / FD / Hausman parity is covered by the
Stata fixtures on the same ``df_panel`` design.
"""

import numpy.testing as npt
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, PooledOLS

import verimetrics as vm


def test_fe_unbalanced_matches_panelols(df_panel_unbalanced):
    pdf = df_panel_unbalanced.set_index(["entity", "time"])
    lm = PanelOLS.from_formula("y ~ x + z + EntityEffects + TimeEffects", pdf).fit()
    r = vm.fe("y ~ x + z", data=df_panel_unbalanced, entity="entity", time="time")
    for name in ("x", "z"):
        npt.assert_allclose(r.coefficients[name], lm.params[name], rtol=1e-6, err_msg=name)


def test_pooled_default_cluster_se_matches_statsmodels(df_panel):
    # Pooled OLS defaults to panel-robust (cluster-by-entity) standard errors,
    # matching Stata's xtreg, vce(cluster) for a pooled model.
    r = vm.PanelContext(df_panel, entity="entity", time="time").pooled("y ~ x + z")
    smr = sm.OLS(df_panel["y"], sm.add_constant(df_panel[["x", "z"]])).fit(
        cov_type="cluster", cov_kwds={"groups": df_panel["entity"].values},
    )
    npt.assert_allclose(r.coefficients.values, smr.params.values, rtol=1e-9)
    npt.assert_allclose(r.std_errors.values, smr.bse.values, rtol=1e-9)


def test_dk_se_matches_linearmodels(df_panel):
    pdf = df_panel.set_index(["entity", "time"])
    lm = PooledOLS.from_formula("y ~ 1 + x + z", pdf).fit(cov_type="kernel")
    r = vm.PanelContext(df_panel, entity="entity", time="time").driscoll_kraay("y ~ x + z")
    npt.assert_allclose(r.std_errors.values, lm.std_errors.values, rtol=1e-9)
