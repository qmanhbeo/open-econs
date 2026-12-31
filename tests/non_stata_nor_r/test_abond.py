import numpy as np
import pandas as pd
import pytest

import open_econs as oe


def _simulate_dynamic_panel(
    n=120, T=8, ar=0.6, beta=0.5, sigma_u=1.0, sigma_e=0.4, seed=0,
):
    rng = np.random.default_rng(seed)
    ent = np.repeat(np.arange(n), T)
    t = np.tile(np.arange(T), n)
    mu = rng.normal(0, sigma_u, size=n)
    # Persistent x so lagged levels are strong GMM instruments (the canonical
    # difference-GMM setup); iid x would be weakly identified and bias the
    # coefficient, exactly as in Stata's xtabond2.
    x = np.zeros(n * T)
    for e in range(n):
        for j in range(T):
            idx = e * T + j
            prev = x[e * T + j - 1] if j > 0 else 0.0
            x[idx] = 0.7 * prev + rng.normal(0, 1)
    y = np.zeros(n * T)
    for e in range(n):
        for j in range(T):
            idx = e * T + j
            lag = y[e * T + j - 1] if j > 0 else 0.0
            y[idx] = ar * lag + beta * x[idx] + mu[e] + rng.normal(0, sigma_e)
    return pd.DataFrame({"y": y, "x": x, "entity": ent, "time": t})


def test_abond_recovery_dimensions_and_wrappers():
    # Coefficient/SE/AR parity is pinned in tests/stata/tests/test_stata_abond.py;
    # this checks recovery of the DGP, the lags=2 bookkeeping and the wrappers.
    df = _simulate_dynamic_panel()
    r = oe.abond("y ~ x", data=df, entity="entity", time="time")
    assert np.isclose(r.coefficients["L1.y"], 0.6, atol=0.08)
    assert np.isclose(r.coefficients["x"], 0.5, atol=0.08)
    assert r.step == "two-step"

    r2 = oe.abond("y ~ x", data=df, entity="entity", time="time", lags=2)
    assert list(r2.coefficients.index) == ["L1.y", "L2.y", "x"]
    assert r2.n_entities == 120
    assert r2.n_obs == 120 * (8 - 3)  # 5 differenced equations per entity
    assert r2.n_instruments == 10  # collapsed default: 1 per depth + 1 IV
    assert r2.hansen_j_dof == r2.n_instruments - 3
    assert r2.ar1_pvalue <= 0.05
    assert r2.ar2_pvalue > 0.05

    pc = oe.PanelContext(df, entity="entity", time="time").abond("y ~ x")
    ctx = oe.Context(df).abond("y ~ x", entity="entity", time="time")
    assert np.allclose(pc.coefficients.values, r.coefficients.values)
    assert np.allclose(ctx.coefficients.values, r.coefficients.values)


@pytest.mark.parametrize(
    "kwargs",
    [{"short": True}, {"step": "three-step"}, {"lags": 0}],
    ids=["too_few_periods", "bad_step", "zero_lags"],
)
def test_abond_invalid_inputs_raise(kwargs):
    df = _simulate_dynamic_panel(n=20)
    if kwargs.pop("short", False):
        df = df[df["time"] < 2].copy()
    with pytest.raises(ValueError):
        oe.abond("y ~ x", data=df, entity="entity", time="time", **kwargs)


def test_abond_degenerate_panels_finite():
    # Many-instrument panel: Hansen J p-value must stay a valid probability.
    big = _simulate_dynamic_panel(n=200, T=12)
    r = oe.abond("y ~ x", data=big, entity="entity", time="time")
    assert 0.0 <= r.hansen_j_pvalue <= 1.0

    # A small but identified panel: 3 entities x T=5 -> 9 differenced
    # equations, 6 instruments, 2 regressors (overidentified).  The estimator
    # must return finite coefficients and standard errors.
    rng = np.random.default_rng(7)
    n, T = 3, 5
    ent = np.repeat(np.arange(n), T)
    t = np.tile(np.arange(T), n)
    x = rng.normal(size=n * T)
    y = np.zeros(n * T)
    for e in range(n):
        for j in range(T):
            idx = e * T + j
            lag = y[e * T + j - 1] if j > 0 else 0.0
            y[idx] = 0.5 * lag + x[idx] + rng.normal(0, 0.1)
    df = pd.DataFrame({"y": y, "x": x, "entity": ent, "time": t})
    r = oe.abond("y ~ x", data=df, entity="entity", time="time", step="one-step")
    assert np.all(np.isfinite(r.coefficients.values))
    assert np.all(np.isfinite(r.std_errors.values))
    assert r.n_entities == n
