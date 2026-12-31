"""Stata parity tests for Panel estimators."""

from __future__ import annotations


import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import open_econs as oe

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

S_PANEL_FE = read_stata("panel_fe")
S_PANEL_FE_TWOWAY = read_stata("panel_fe_twoway")
S_PANEL_RE = read_stata("panel_re")
S_PANEL_POOLED = read_stata("panel_pooled")
S_PANEL_FD = read_stata("panel_fd")
S_PANEL_HAUSMAN = read_stata("panel_hausman")
S_PANEL_FE_MW_CLUSTER = read_stata("panel_fe_multiway_cluster")


def _vec(s: dict, prefix: str, terms: list[str]) -> list[float]:
    return [s[f"{prefix}_{t}"] for t in terms]


# ── Stata parity ─────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("kwargs", "stata", "twoway"),
    [
        # Stata `xtreg y x z, fe` — one-way entity FE only
        ({"entity": "entity"}, S_PANEL_FE, False),
        # Stata `xtreg y x z i.time, fe` — entity FE + time dummies
        ({"entity": "entity", "time": "time"}, S_PANEL_FE_TWOWAY, True),
    ],
    ids=["oneway", "twoway"],
)
def test_fe_xtreg(df_panel, kwargs, stata, twoway):
    r = oe.fe("y ~ x + z", data=df_panel, cov_type="nonrobust", **kwargs)
    npt.assert_allclose(r.coefficients.values, _vec(stata, "b", ["x", "z"]), rtol=1e-6)
    npt.assert_allclose(r.std_errors.values, _vec(stata, "se", ["x", "z"]), rtol=1e-6)
    npt.assert_allclose(r.r_squared, stata["r2_w"], rtol=1e-6)
    assert r.nobs == int(stata["N"])
    if twoway:
        assert r.df_resid == int(stata["df_r"])


@pytest.mark.parametrize(
    ("method", "kwargs", "stata", "terms"),
    [
        # linearmodels uses "unadjusted" not "nonrobust"
        ("re", {"cov_type": "unadjusted"}, S_PANEL_RE, ["int", "x", "z"]),
        ("pooled", {"cov_type": "nonrobust"}, S_PANEL_POOLED, ["int", "x", "z"]),
        # Stata: manual diff + regress with noconstant
        # OE: linearmodels FirstDifferenceOLS (same: forbids intercept)
        ("diff", {}, S_PANEL_FD, ["x", "z"]),
    ],
)
def test_panel_context_estimators(df_panel, method, kwargs, stata, terms):
    ctx = oe.PanelContext(df_panel, entity="entity", time="time")
    r = getattr(ctx, method)("y ~ x + z", **kwargs)
    npt.assert_allclose(r.coefficients.values, _vec(stata, "b", terms), rtol=1e-6)
    npt.assert_allclose(r.std_errors.values, _vec(stata, "se", terms), rtol=1e-6)


def test_hausman(df_panel):
    ctx = oe.PanelContext(df_panel, entity="entity", time="time")
    # One-way entity FE to match Stata's xtreg y x z, fe
    fe_r = ctx.fe("y ~ x + z", cov_type="nonrobust", entity="entity", time=None)
    # linearmodels uses "unadjusted" not "nonrobust"
    re_r = ctx.re("y ~ x + z", cov_type="unadjusted")
    h = ctx.hausman(fe_r, re_r)
    npt.assert_allclose([h.statistic, h.p_value],
                        [S_PANEL_HAUSMAN["chi2"], S_PANEL_HAUSMAN["p"]], rtol=1e-6)


def test_fe_multiway_cluster(df_panel):
    """D3: FE with multiway cluster SEs — OE (pyfixest CRV1) vs Stata
    ``reghdfe y x z, absorb(entity time) vce(cluster entity time)``."""
    s = S_PANEL_FE_MW_CLUSTER
    r = oe.fe("y ~ x + z", data=df_panel, entity="entity", time="time",
              cluster=["entity", "time"])
    npt.assert_allclose(r.coefficients.values, _vec(s, "b", ["x", "z"]), rtol=1e-6)
    npt.assert_allclose(r.std_errors.values, _vec(s, "se", ["x", "z"]), rtol=1e-4)
    assert r.nobs == int(s["N"])


# ── fe() regressions and input validation (no Stata anchor) ─────────────

@pytest.mark.parametrize(
    "kwargs",
    [
        {"entity": "entity", "cov_type": "nonrobust"},
        {"time": "time", "cov_type": "HC1"},
        {"entity": "entity", "time": "time", "cov_type": "nonrobust"},
        {"entity": "entity", "cluster": "entity", "cov_type": "HC1"},
        {"fixed_effects": ["entity", "time"], "cov_type": "HC1"},
    ],
    ids=["entity", "time", "twoway", "clustered", "fixed_effects"],
)
def test_fe_vcov_index_matches_coefficients(df_panel, kwargs):
    """Regression: fe().coefficients.index must equal fe().vcov().index.

    Prevents recurrence of the bug where sm.OLS on a bare numpy array
    auto-generated ['x1','x2'] names that desynced vcov() from
    coefficients, breaking ctx.hausman().
    """
    r = oe.fe("y ~ x + z", data=df_panel, **kwargs)
    pd.testing.assert_index_equal(r.coefficients.index, r.vcov().index)


@pytest.mark.parametrize(
    ("kwargs", "exc", "match"),
    [
        ({"entity": "entity", "cov_type": "HC2"}, oe.VcovTypeNotSupportedError, None),
        ({"entity": "entity", "cov_type": "HC3"}, oe.VcovTypeNotSupportedError, None),
        ({"entity": "entity", "fixed_effects": ["entity"]}, ValueError, "not both"),
        ({"time": "time", "fixed_effects": ["time"]}, ValueError, "not both"),
        ({}, ValueError, "At least one of"),
    ],
    ids=["hc2", "hc3", "fe_and_entity", "fe_and_time", "no_fe"],
)
def test_fe_rejects_invalid_spec(df_panel, kwargs, exc, match):
    with pytest.raises(exc, match=match):
        oe.fe("y ~ x + z", data=df_panel, **kwargs)


@pytest.mark.parametrize(
    "legacy",
    [{"entity": "entity"}, {"entity": "entity", "time": "time"}],
    ids=["1way", "2way"],
)
def test_fixed_effects_kwarg_matches_entity_time(df_panel, legacy):
    """fixed_effects=[...] produces identical results to entity=/time=."""
    r_legacy = oe.fe("y ~ x + z", data=df_panel, cov_type="HC1", **legacy)
    r_fe = oe.fe("y ~ x + z", data=df_panel, fixed_effects=list(legacy.values()),
                 cov_type="HC1")
    npt.assert_allclose(r_fe.coefficients.values, r_legacy.coefficients.values, rtol=1e-10)
    npt.assert_allclose(r_fe.std_errors.values, r_legacy.std_errors.values, rtol=1e-10)
    assert r_fe.nobs == r_legacy.nobs


def test_fixed_effects_3way_matches_pyfixest(df_panel):
    """3-way FE (no Stata/R anchor) matches a direct pyfixest.feols call."""
    import pyfixest as pf

    df = df_panel.copy()
    df["industry"] = np.random.default_rng(42).choice(["a", "b", "c"], len(df))

    r_oe = oe.fe("y ~ x + z", data=df, fixed_effects=["entity", "time", "industry"],
                 cov_type="HC1")
    r_pf = pf.feols("y ~ x + z | entity + time + industry", data=df, vcov="HC1")

    npt.assert_allclose(r_oe.coefficients.values, r_pf.coef().values, rtol=1e-6)
    npt.assert_allclose(r_oe.std_errors.values, r_pf.se().values, rtol=1e-6)
    assert r_oe.nobs == r_pf._N
