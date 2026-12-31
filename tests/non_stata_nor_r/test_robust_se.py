"""Multi-way cluster and panel-HAC SEs for ``oe.ols``.

One-way cluster, HC1 and time-series HAC (both ``hac_adjust`` branches) are
pinned against Stata in ``tests/stata/tests/test_stata_ols.py``.
"""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import open_econs as oe


def _make_panel(n=50, T=6, seed=1):
    rng = np.random.default_rng(seed)
    ent = np.repeat(np.arange(n), T)
    t = np.tile(np.arange(T), n)
    x = rng.normal(size=n * T)
    z = rng.normal(size=n * T)
    g = rng.normal(size=n * T)
    y = 1.2 * x - 0.5 * z + g[ent] + rng.normal(size=n * T)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "firm": ent, "year": 2000 + t, "time": t})
    df["industry"] = (df["firm"] + df["year"]) % 7
    return df


def _manual_minik(Xv, resid, groups):
    """Cameron-Gelbach-Miller inclusion-exclusion multi-way cluster SEs."""
    scores = Xv * resid[:, None]
    XtX_inv = np.linalg.inv(Xv.T @ Xv)

    def B(g):
        bb = np.zeros((Xv.shape[1], Xv.shape[1]))
        for gg in np.unique(g):
            s = scores[g == gg].sum(0)
            bb += np.outer(s, s)
        return bb

    Bt = np.zeros((Xv.shape[1], Xv.shape[1]))
    for size in range(1, len(groups) + 1):
        sign = -1 if size % 2 == 0 else 1
        for combo in combinations(range(len(groups)), size):
            inter = groups[combo[0]]
            for d in combo[1:]:
                inter = inter * (groups[d].max() + 2) + groups[d]
            Bt += sign * B(inter)
    d = np.diag(XtX_inv @ Bt @ XtX_inv)
    return np.sqrt(np.where(d > 0, d, np.nan))


@pytest.mark.parametrize("clusters", [["firm", "year"], ["firm", "year", "industry"]],
                         ids=["two_way", "three_way"])
def test_multiway_cluster_matches_manual_minik(clusters):
    df = _make_panel()
    r = oe.ols("y ~ x + z", data=df, cluster=clusters)
    Xv = sm.add_constant(df[["x", "z"]]).values
    resid = sm.OLS(df["y"], Xv).fit().resid.values
    groups = [df[c].values.astype(int) for c in clusters]
    np.testing.assert_allclose(r.std_errors.values, _manual_minik(Xv, resid, groups),
                               rtol=1e-9, equal_nan=True)
    assert r.cov_type.startswith("cluster(")


def test_hac_adjust_lags0_matches_hc1():
    rng = np.random.default_rng(42)
    n = 100
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "time": np.arange(n)})
    r_hac = oe.ols("y ~ x", data=df, cov_type="HAC", lags=0, time="time", hac_adjust=True)
    r_hc1 = oe.ols("y ~ x", data=df, cov_type="HC1")
    np.testing.assert_allclose(r_hac.std_errors.values, r_hc1.std_errors.values, rtol=1e-10)


def test_hac_adjust_panel_cluster():
    df = _make_panel(n=10, T=12, seed=7)
    r0 = oe.ols("y ~ x + z", data=df, cov_type="HAC", lags=1, time="time",
                cluster="firm", hac_adjust=False)
    r1 = oe.ols("y ~ x + z", data=df, cov_type="HAC", lags=1, time="time",
                cluster="firm", hac_adjust=True)
    assert np.all(np.isfinite(r0.std_errors.values))
    assert "HAC(1)" in r0.cov_type
    n_obs, k = len(df), 3  # intercept, x, z
    np.testing.assert_allclose(r1.std_errors.values / r0.std_errors.values,
                               np.sqrt(n_obs / (n_obs - k)), rtol=1e-10)
