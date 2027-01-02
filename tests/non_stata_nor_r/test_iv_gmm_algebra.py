"""iv() and gmm(): redundant instruments, and covariances against their definitions."""

from __future__ import annotations

import time
import warnings

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.models import _gmm_core as core

ESTIMATORS = [vm.iv, vm.gmm]


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    n = 600
    d = pd.DataFrame({
        "w": rng.normal(size=n), "z1": rng.normal(size=n), "z2": rng.normal(size=n),
        "year": rng.integers(0, 4, n), "quarter": rng.integers(0, 3, n),
    })
    u = rng.normal(size=n)
    d["x"] = d.z1 + d.z2 + 0.5 * d.w + 0.2 * d.quarter * d.year + u + rng.normal(size=n)
    d["y"] = 1 + d.x + d.w + u + rng.normal(size=n)
    d["z3"] = d.z1 - 2 * d.z2 + 1
    d["w2"] = 3 * d.w
    return d


@pytest.mark.parametrize("est", ESTIMATORS)
def test_redundant_instruments_do_not_matter(df, est):
    ref = est("y ~ w | x ~ z1 + z2", df)
    with pytest.warns(vm.CollinearityWarning, match=r"1 redundant instrument.*z3"):
        r = est("y ~ w | x ~ z1 + z2 + z3", df)
    npt.assert_allclose(r.coefficients, ref.coefficients, rtol=1e-10)
    npt.assert_allclose(r.std_errors, ref.std_errors, rtol=1e-10)
    assert r.omitted == ()
    with pytest.raises(vm.CollinearityError, match="z3"):
        est("y ~ w | x ~ z1 + z2 + z3", df, collinear="raise")


@pytest.mark.parametrize("est", ESTIMATORS)
def test_collinear_regressor_is_omitted(df, est):
    with pytest.warns(vm.CollinearityWarning, match="w2"):
        r = est("y ~ w + w2 | x ~ z1 + z2", df)
    npt.assert_allclose(r.coefficients, est("y ~ w | x ~ z1 + z2", df).coefficients, rtol=1e-10)
    assert r.omitted == ("w2",)
    assert "w2" in r.summary()
    with pytest.raises(vm.CollinearityError, match="w2"):
        est("y ~ w + w2 | x ~ z1 + z2", df, collinear="raise")


@pytest.mark.parametrize("est", ESTIMATORS)
def test_too_few_usable_instruments(df, est):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(vm.SpecificationError, match="not identified"):
            est("y ~ w | x ~ w2", df)
        with pytest.raises(vm.CollinearityError, match="w2"):
            est("y ~ w | w2 ~ z1", df)


def test_interacted_dummies_as_instruments(df):
    """Quarter x year instruments beside year dummies (Angrist and Krueger 1991)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = vm.iv("y ~ C(year) | x ~ C(quarter):C(year)", df, vcov="iid")
    cells = pd.get_dummies(df.quarter * 10 + df.year).to_numpy(float)
    W = pd.get_dummies(df.year).to_numpy(float)
    X = np.column_stack([W, df.x])
    Xp = cells @ np.linalg.lstsq(cells, X, rcond=None)[0]
    b = np.linalg.solve(Xp.T @ X, Xp.T @ df.y)
    e = df.y.to_numpy() - X @ b
    npt.assert_allclose(r.coefficients["x"], b[-1], rtol=1e-9)
    Pe = cells @ np.linalg.lstsq(cells, e, rcond=None)[0]
    npt.assert_allclose(r.hansen_j_stat, len(e) * (Pe @ Pe) / (e @ e), rtol=1e-7)


@pytest.mark.parametrize("vcov", ["iid", "HC0", "HC1", "HC2", "HC3"])
def test_large_sample(vcov):
    """No n-by-n matrix: 60,000 rows would need 29 GB."""
    rng = np.random.default_rng(1)
    n = 60_000
    d = pd.DataFrame({"z": rng.normal(size=n), "u": rng.normal(size=n)})
    d["x"] = d.z + d.u
    d["y"] = d.x + d.u
    start = time.time()
    assert abs(vm.iv("y ~ 1 | x ~ z", d, vcov=vcov).coefficients["x"] - 1) < 0.05
    assert abs(vm.gmm("y ~ 1 | x ~ z", d).coefficients["x"] - 1) < 0.05
    assert time.time() - start < 20


@pytest.mark.parametrize("case", ["rows", "cluster", "series", "panel"])
def test_windmeijer_from_numerical_derivative(case):
    """V2 + D V1 D' + D V2 + V2 D', D the derivative of the two-step estimate
    with respect to the one-step estimate that the weights were built from."""
    rng = np.random.default_rng(0)
    n = 200
    Z = np.column_stack([np.ones(n), rng.normal(size=(n, 4))])
    X = np.column_stack([Z[:, :2], Z[:, 2:] @ [1, 1, 0.5] + rng.normal(size=n)])
    Y = X @ [1, 2, 3] + np.convolve(rng.normal(size=n + 4), np.ones(5), "valid")
    panel, period = np.repeat(np.arange(8), 25), np.tile(rng.permutation(25), 8)
    ent, t, lags = {
        "rows": (np.arange(n), None, None), "cluster": (panel, None, None),
        "series": (np.zeros(n, int), np.arange(n), 4), "panel": (panel, period, 4),
    }[case]

    def S(b):
        m = Z * (Y - X @ b)[:, None]
        if lags is None:
            K = ent[:, None] == ent[None, :]
        else:
            K = (ent[:, None] == ent[None, :]) * np.clip(
                1 - np.abs(t[:, None] - t[None, :]) / (lags + 1), 0, None)
        return m.T @ K @ m

    G = Z.T @ X
    P1 = np.linalg.solve(G.T @ np.linalg.solve(Z.T @ Z, G), G.T @ np.linalg.inv(Z.T @ Z))
    b1 = P1 @ Z.T @ Y
    A2 = np.linalg.inv(S(b1))
    V2 = np.linalg.inv(G.T @ A2 @ G)
    b2 = V2 @ G.T @ A2 @ Z.T @ Y
    a = A2 @ Z.T @ (Y - X @ b2)
    h = 1e-5
    D = np.column_stack([
        -V2 @ G.T @ A2 @ ((S(b1 + h * v) - S(b1 - h * v)) / (2 * h)) @ a for v in np.eye(3)
    ])
    V = V2 + D @ P1 @ S(b1) @ P1.T @ D.T + D @ V2 + V2 @ D.T
    r = core.estimate_gmm(Y, X, Z, ent, "two-step", robust=True, windmeijer=True,
                          time_labels=t, max_lags=lags)
    npt.assert_allclose(r["b"], b2, rtol=1e-9)
    npt.assert_allclose(r["V"], V, rtol=1e-7)


@pytest.mark.parametrize("vcov", ["iid", "HC0", "HC1", "HC2", "HC3"])
@pytest.mark.parametrize("convention", ["stata", "r"])
def test_vcov_agrees_with_std_errors(df, vcov, convention):
    r = vm.iv("y ~ w | x ~ z1 + z2", df, vcov=vcov, convention=convention)
    npt.assert_allclose(np.sqrt(np.diag(r.vcov())), r.std_errors, rtol=1e-12)
    assert r.hansen_j_dof == 1
    assert "Sargan (overid) chi2(1):" in r.summary()


@pytest.mark.parametrize("vcov", ["iid", "HC1"])
def test_regressor_as_its_own_instrument(df, vcov):
    r = vm.iv("y ~ w | x ~ xx", df.assign(xx=df.x), vcov=vcov, convention="r")
    ols = vm.ols("y ~ w + x", df, vcov=vcov)
    npt.assert_allclose(r.coefficients["x"], ols.coefficients["x"], rtol=1e-10)
    npt.assert_allclose(r.std_errors["x"], ols.std_errors["x"], rtol=1e-10)
    assert np.isinf(r.first_stage_f["x"]) and np.isinf(r.cragg_donald_stat)
