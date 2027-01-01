"""oe.boottest: the closed-form WCR bootstrap against a brute-force loop.

Stata/R parity is in tests/r/tests/test_r_wildboot.py; this file checks the
random-draw paths (Webb, Mammen) and the argument checks.
"""

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(11)
    g = np.repeat(np.arange(6), [10, 14, 9, 20, 12, 15])
    shock = rng.normal(size=6)[g]
    x1 = rng.normal(size=len(g)) + 0.3 * shock
    x2 = rng.normal(size=len(g))
    return pd.DataFrame({"g": g, "x1": x1, "x2": x2,
                         "y": 0.5 + 0.3 * x1 + shock + rng.normal(size=len(g))})


def _brute_t(X, y, cl, r, j):
    G = cl.max() + 1
    N, K = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    meat = sum(np.outer(X[cl == h].T @ u[cl == h], X[cl == h].T @ u[cl == h]) for h in range(G))
    V = XtXi @ meat @ XtXi * G / (G - 1) * (N - 1) / (N - K)
    return (b[j] - r) / np.sqrt(V[j, j])


@pytest.mark.parametrize("weights", ["webb", "mammen"])
def test_random_draws_match_brute_force(df, weights):
    m = oe.ols("y ~ x1 + x2", data=df, cluster="g")
    b = oe.boottest(m, "x1", data=df, r=0.1, weights=weights, reps=199, seed=3)
    assert not b.enumerated and b.reps == 199
    # Rebuild the same draws and bootstrap by brute force.
    from verimetrics.inference.wildboot import _weights
    V, _ = _weights(6, 199, weights, 3)
    X = np.column_stack([np.ones(len(df)), df.x1, df.x2])
    y = df.y.to_numpy()
    cl = df.g.to_numpy()
    Xo = X[:, [0, 2]]
    yr = y - 0.1 * X[:, 1]
    fit = Xo @ np.linalg.lstsq(Xo, yr, rcond=None)[0] + 0.1 * X[:, 1]
    ut = y - fit
    t0 = _brute_t(X, y, cl, 0.1, 1)
    ts = np.array([_brute_t(X, fit + ut * v[cl], cl, 0.1, 1) for v in V])
    npt.assert_allclose(b.t_stat, t0, rtol=1e-12)
    assert b.p_value == pytest.approx(np.mean(np.abs(ts) > abs(t0) + 1e-9 * abs(t0)))
    again = oe.boottest(m, "x1", data=df, r=0.1, weights=weights, reps=199, seed=3)
    assert again.p_value == b.p_value


def test_argument_checks(df):
    m = oe.ols("y ~ x1 + x2", data=df)
    with pytest.raises(oe.SpecificationError, match="not clustered"):
        oe.boottest(m, "x1", data=df)
    mc = oe.ols("y ~ x1 + x2", data=df, cluster="g")
    with pytest.raises(oe.SpecificationError, match="not a coefficient"):
        oe.boottest(mc, "x3", data=df)
    with pytest.raises(oe.SpecificationError, match="weights"):
        oe.boottest(mc, "x1", data=df, weights="normal")
    with pytest.raises(oe.SpecificationError, match="after oe.ols"):
        oe.boottest(oe.logit("g ~ x1", data=df.assign(g=(df.g > 2).astype(int))), "x1", data=df)
    r = oe.boottest(mc, "x1", data=df)
    assert r.enumerated and r.reps == 64
    assert list(r.tidy().columns) == ["term", "null", "statistic", "p_value",
                                      "conf_low", "conf_high", "reps", "n_clusters"]
