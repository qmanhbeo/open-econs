import numpy as np
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.errors import (
    CollinearityError,
    CollinearityWarning,
    ConventionWarning,
    DataError,
    NumericalWarning,
    SpecificationError,
)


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
    r = vm.abond("y ~ x", data=df, entity="entity", time="time")
    assert np.isclose(r.coefficients["L1.y"], 0.6, atol=0.08)
    assert np.isclose(r.coefficients["x"], 0.5, atol=0.08)
    assert r.step == "two-step"

    r2 = vm.abond("y ~ x", data=df, entity="entity", time="time", lags=2)
    assert list(r2.coefficients.index) == ["L1.y", "L2.y", "x"]
    assert r2.n_entities == 120
    assert r2.n_obs == 120 * (8 - 3)  # 5 differenced equations per entity
    assert r2.n_instruments == 12  # collapsed: y and x, each from t-2 to t-7
    assert r2.hansen_j_dof == r2.n_instruments - 3
    assert r2.ar1_pvalue <= 0.05
    assert r2.ar2_pvalue > 0.05

    pc = vm.PanelContext(df, entity="entity", time="time").abond("y ~ x")
    assert np.allclose(pc.coefficients.values, r.coefficients.values)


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
        vm.abond("y ~ x", data=df, entity="entity", time="time", **kwargs)


def test_abond_degenerate_panels_finite():
    # Many-instrument panel: Hansen J p-value must stay a valid probability.
    big = _simulate_dynamic_panel(n=200, T=12)
    r = vm.abond("y ~ x", data=big, entity="entity", time="time")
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
    r = vm.abond("y ~ x", data=df, entity="entity", time="time", step="one-step")
    assert np.all(np.isfinite(r.coefficients.values))
    assert np.all(np.isfinite(r.std_errors.values))
    assert r.n_entities == n


# ── panels with gaps, missing values and redundant instruments ────────────────


def _gappy_panel():
    """Late entrants, early leavers, holes in the middle and a missing x."""
    df = _simulate_dynamic_panel(n=60, T=9, seed=3)
    rng = np.random.default_rng(5)
    late = (df["entity"] % 5 == 0) & (df["time"] < 2)
    early = (df["entity"] % 7 == 0) & (df["time"] > 6)
    hole = rng.random(len(df)) < 0.06
    df = df[~(late | early | hole)].copy()
    df.loc[rng.random(len(df)) < 0.05, "x"] = np.nan
    return df.sample(frac=1, random_state=1)


def _by_hand(df, lags, collapse, y_from, x_from):
    """One-step robust difference GMM written out from its definition."""
    y = {(e, t): v for e, t, v in zip(df["entity"], df["time"], df["y"])}
    x = {(e, t): v for e, t, v in zip(df["entity"], df["time"], df["x"]) if v == v}
    T = int(df["time"].max()) + 1

    def d(s, e, t):
        return s[e, t] - s[e, t - 1] if (e, t) in s and (e, t - 1) in s else np.nan

    eqs = []
    for e in sorted(df["entity"].unique()):
        for t in range(T):
            row = [d(y, e, t), *(d(y, e, t - k) for k in range(1, lags + 1)), d(x, e, t)]
            if np.isfinite(row).all():
                eqs.append((e, t, row))
    M = np.array([r for _, _, r in eqs])
    Y, X = M[:, 0], M[:, 1:]
    Z = []
    for s, start in ((y, y_from), (x, x_from)):
        for k in range(start, T):
            for period in [None] if collapse else range(T):
                col = [s.get((e, t - k), 0.0) if period in (None, t) else 0.0 for e, t, _ in eqs]
                if np.any(col):
                    Z.append(col)
    Z = np.array(Z).T
    H = np.array([[2.0 * (t == u) - (abs(t - u) == 1) if e == f else 0.0
                   for f, u, _ in eqs] for e, t, _ in eqs])
    A = np.linalg.pinv(Z.T @ H @ Z, rcond=1e-12, hermitian=True)
    bread = np.linalg.inv(X.T @ Z @ A @ Z.T @ X)
    P = bread @ X.T @ Z @ A
    b = P @ Z.T @ Y
    u = Y - X @ b
    ids = np.array([e for e, _, _ in eqs])
    g = np.array([Z[ids == e].T @ u[ids == e] for e in np.unique(ids)])
    return len(eqs), Z.shape[1], b, np.sqrt(np.diag(P @ g.T @ g @ P.T))


@pytest.mark.parametrize("collapse", [True, False])
@pytest.mark.parametrize("lags", [1, 2])
def test_abond_unbalanced_panel_with_gaps(lags, collapse):
    """Lags are calendar lags, and every observed value serves as instrument."""
    df = _gappy_panel()
    n, _, b, se = _by_hand(df, lags, collapse, y_from=2, x_from=1)
    r = vm.abond("y ~ x", data=df, entity="entity", time="time", lags=lags, step="one-step",
                 collapse=collapse, small=False, gmm_lags={"y": (2, None), "x": (1, None)})
    assert r.n_obs == n
    np.testing.assert_allclose(r.coefficients, b, rtol=1e-8)
    np.testing.assert_allclose(r.std_errors, se, rtol=1e-8)
    np.testing.assert_allclose(np.sqrt(np.diag(r.vcov())), r.std_errors, rtol=1e-12)
    # A row that is absent and a row of missing values are the same thing.
    full = pd.MultiIndex.from_product([range(60), range(9)], names=["entity", "time"])
    filled = df.set_index(["entity", "time"]).reindex(full).reset_index()
    same = vm.abond("y ~ x", data=filled, entity="entity", time="time", lags=lags,
                    step="one-step", collapse=collapse, small=False,
                    gmm_lags={"y": (2, None), "x": (1, None)})
    np.testing.assert_allclose(same.std_errors, r.std_errors, rtol=1e-12)


def test_abond_default_lags_match_by_hand():
    df = _gappy_panel()
    for lags in (1, 2):
        n, n_z, b, se = _by_hand(df, lags, True, y_from=2, x_from=2)
        r = vm.abond("y ~ x", data=df, entity="entity", time="time", lags=lags,
                     step="one-step", small=False)
        assert (r.n_obs, r.n_instruments) == (n, n_z)
        np.testing.assert_allclose(r.coefficients, b, rtol=1e-8)
        np.testing.assert_allclose(r.std_errors, se, rtol=1e-8)


def test_abond_year_effects_with_redundant_instruments():
    """Time dummies span each other after differencing; results stay finite."""
    df = _gappy_panel()
    kw = {"entity": "entity", "time": "time", "step": "one-step", "exogenous": ["C(time)"]}
    with pytest.warns(CollinearityWarning):
        r = vm.abond("y ~ x + C(time)", data=df, **kw)
    assert r.omitted and not set(r.omitted) & set(r.coefficients.index)
    assert np.abs(r.coefficients).max() < 10
    assert r.hansen_j_dof == r.n_instruments - len(r.coefficients)
    with pytest.raises(CollinearityError):
        vm.abond("y ~ x + C(time)", data=df, collinear="raise", **kw)


def test_abond_time_index():
    df = _gappy_panel()
    base = vm.abond("y ~ x", data=df, entity="entity", time="time")
    for when in (1960 + 5 * df["time"], pd.to_datetime((1960 + df["time"]).astype(str))):
        r = vm.abond("y ~ x", data=df.assign(time=when), entity="entity", time="time")
        np.testing.assert_allclose(r.std_errors, base.std_errors, rtol=1e-10)
    coded = df.assign(time=200009 + df["time"] + 88 * (df["time"] > 3))  # yyyymm
    with pytest.warns(ConventionWarning, match="not observed for any entity"):
        vm.abond("y ~ x", data=coded, entity="entity", time="time")


def test_abond_warns_when_two_step_weight_is_singular():
    df = _simulate_dynamic_panel(n=12)
    with pytest.warns(NumericalWarning, match="two-step"):
        vm.abond("y ~ x", data=df, entity="entity", time="time", collapse=False)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"exogenous": ["w"]}, SpecificationError),
        ({"gmm_lags": {"w": 2}}, SpecificationError),
        ({"gmm_lags": {"y": (1, None)}}, SpecificationError),
        ({"gmm_lags": {"x": (3, 2)}}, SpecificationError),
        ({"gmm_lags": {"y": 40, "x": 40}}, DataError),
        ({"time": "nope"}, SpecificationError),
        ({"gmm_lags": {"y": [(2, 3), (1, 1)]}}, SpecificationError),
        ({"gmm_lags": {"x": 0}, "system": True}, SpecificationError),
        ({"exogenous": {"x": "level"}}, SpecificationError),
        ({"exogenous": {"x": "levels"}, "system": True}, SpecificationError),
    ],
)
def test_abond_bad_options_raise(kwargs, error):
    df = _simulate_dynamic_panel(n=20)
    with pytest.raises(error):
        vm.abond("y ~ x", **{"data": df, "entity": "entity", "time": "time", **kwargs})


def test_abond_repeated_period_raises():
    df = _simulate_dynamic_panel(n=20)
    with pytest.raises(DataError, match="at most one row per period"):
        vm.abond("y ~ x", data=pd.concat([df, df.head(1)]), entity="entity", time="time")


def test_system_gmm_on_an_unbalanced_panel():
    """Any design works now; persistent series are where it helps."""
    df = _simulate_dynamic_panel(n=300, T=7, ar=0.9, sigma_u=0.1, seed=2)
    rng = np.random.default_rng(1)
    df = df[rng.random(len(df)) > 0.05].copy()
    df["z"] = rng.normal(size=len(df))
    kw = {"entity": "entity", "time": "time", "system": True}
    r = vm.abond("y ~ x + z", data=df, exogenous=["z"], **kw)
    usable = df.sort_values(["entity", "time"])
    follows = usable.groupby("entity")["time"].diff() == 1
    assert r.n_obs == int(follows.sum())  # level equation: y and its lag observed
    assert list(r.coefficients.index) == ["L1.y", "x", "z", "_cons"]
    assert abs(r.coefficients["L1.y"] - 0.9) < 4 * r.std_errors["L1.y"] < 0.2
    assert "system GMM" in r.summary()
    # The level equation only: one instrument fewer
    less = vm.abond("y ~ x + z", data=df, exogenous={"z": "level"}, **kw)
    assert less.n_instruments == r.n_instruments - 1
    # Neither row order nor rows that are only missing values matter
    full = pd.MultiIndex.from_product([range(300), range(7)], names=["entity", "time"])
    filled = df.set_index(["entity", "time"]).reindex(full).reset_index().sample(frac=1, random_state=0)
    same = vm.abond("y ~ x + z", data=filled, exogenous=["z"], **kw)
    np.testing.assert_allclose(same.std_errors, r.std_errors, rtol=1e-9)


def test_system_gmm_uncollapsed_and_more_lags():
    df = _simulate_dynamic_panel(n=150, T=7)
    kw = {"data": df, "entity": "entity", "time": "time", "system": True, "step": "one-step"}
    few, many = vm.abond("y ~ x", **kw), vm.abond("y ~ x", collapse=False, **kw)
    assert many.n_instruments > few.n_instruments
    two = vm.abond("y ~ x", lags=2, **kw)
    assert list(two.coefficients.index) == ["L1.y", "L2.y", "x", "_cons"]
    assert two.hansen_j_dof == two.n_instruments - 4
