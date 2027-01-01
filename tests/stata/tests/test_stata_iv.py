"""Stata parity tests for IV / 2SLS."""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..stata_runner import INPUTS_DIR, read_stata

pytestmark = pytest.mark.stata

S_IV = read_stata("iv_basic")
S_IV_CLUSTER = read_stata("iv_cluster")
S_IV_ROBUST = read_stata("iv_robust")
S_IV_CLUSTER_PANEL = read_stata("iv_cluster_panel")
S_IV_FE = read_stata("iv_fe")


@pytest.mark.parametrize(
    ("data", "formula", "kwargs", "stata", "exog"),
    [
        # Nonrobust just-identified IV-2SLS vs ``ivregress 2sls``.
        ("df_iv", "y ~ x2 | x ~ z", {"vcov": "iid"}, S_IV, "x2"),
        # Single-way cluster-robust vs ``ivregress, vce(cluster)``.
        ("df_iv_cluster", "y ~ w | x ~ z", {"cluster": "firm"}, S_IV_CLUSTER, "w"),
        # HC1 robust, overidentified vs ``ivregress, vce(robust)``.
        ("df_iv_panel", "y ~ w | x ~ z1 + z2", {"vcov": "robust"}, S_IV_ROBUST, "w"),
        # Cluster-robust, overidentified vs ``ivregress, vce(cluster id)``.
        ("df_iv_panel", "y ~ w | x ~ z1 + z2", {"cluster": "id"}, S_IV_CLUSTER_PANEL, "w"),
    ],
    ids=["basic", "cluster", "robust_overid", "cluster_overid"],
)
def test_iv_2sls(request, data, formula, kwargs, stata, exog):
    r = vm.iv(formula, data=request.getfixturevalue(data), **kwargs)
    terms = ["int", exog, "x"]
    names = ["Intercept", exog, "x"]
    npt.assert_allclose(r.coefficients[names].values, [stata[f"b_{t}"] for t in terms], rtol=1e-6)
    npt.assert_allclose(r.std_errors[names].values, [stata[f"se_{t}"] for t in terms], rtol=1e-6)
    if "N" in stata:
        assert r.nobs == int(stata["N"])


@pytest.mark.parametrize(("vcov", "sfx"), [("iid", "n"), ("robust", "r")])
def test_iv_fe_xtivreg(df_iv_panel, vcov, sfx):
    """FE IV-2SLS (pyfixest within-path) matches Stata ``xtivreg, fe``.

    The within transform sweeps the intercept, so coefficients/SEs are the
    two slope terms ``w`` and ``x`` only.  Stata ``vce(robust)`` is implemented
    as **cluster-robust by the entity id** on the demeaned data
    (xtivreg.ado ``within`` program, cluster==2 branch -> ``_regress ...,
    cluster(id)``) -- NOT a heteroskedastic HC estimator.  OE reproduces this
    exactly via the ``fe_robust="xtivreg"`` toggle (default for FE).
    """
    r = vm.iv("y ~ w | x ~ z1 + z2", data=df_iv_panel, entity="id", vcov=vcov)
    npt.assert_allclose([r.coefficients["w"], r.coefficients["x"]],
                        [S_IV_FE[f"bw_{sfx}"], S_IV_FE[f"bx_{sfx}"]], rtol=1e-6)
    npt.assert_allclose([r.std_errors["w"], r.std_errors["x"]],
                        [S_IV_FE[f"sew_{sfx}"], S_IV_FE[f"sex_{sfx}"]], rtol=1e-6)


@pytest.mark.parametrize("vcov", ["iid", "robust"])
def test_first_stage_matches_stata_manual(vcov):
    """``estat firststage`` as printed in the Stata manual.

    [R] ivregress postestimation, examples 3 and 4, on Stata's public ``hsng``
    data.  Compared at the printed precision.  The minimum eigenvalue
    statistic (Cragg-Donald) must not move with ``vcov``.
    """
    hsng = pd.read_csv(INPUTS_DIR / "hsng.csv")
    one = vm.iv("rent ~ pcturban | hsngval ~ faminc + C(region)", data=hsng, vcov=vcov)
    two = vm.iv("rent ~ pcturban | hsngval + faminc ~ C(region) + popden", data=hsng, vcov=vcov)
    assert f"{one.cragg_donald_stat:.4f}" == "13.2978"
    assert f"{two.cragg_donald_stat:.5f}" == "2.51666"
    if vcov == "iid":
        assert f"{one.first_stage_f['hsngval']:.4f}" == "13.2978"
