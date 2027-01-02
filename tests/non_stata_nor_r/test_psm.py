"""psm(): interface, and the estimator against its definition written as loops.

Stata's numbers are in tests/stata/tests/test_stata_psm.py, R's in
tests/r/tests/test_r_psm.py.
"""

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.errors import (
    CollinearityWarning,
    DataError,
    NumericalWarning,
    RowsDroppedWarning,
    SpecificationError,
)
from verimetrics.models.causal.balance import balance as _balance

FIXTURE = "tests/stata/fixtures/inputs/df_psm.csv"
KW = {"outcome": "y", "treatment": "t"}


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIXTURE).assign(
        g=lambda d: d["x1"].round(), k=lambda d: (d["x2"] > 0).astype(int))


def _sets(ps, pool, i, m):
    """The m nearest of *pool* to i on the score, with ties."""
    dist = np.abs(ps[pool] - ps[i])
    return pool[dist <= np.sort(dist)[min(m, len(pool)) - 1] + 1e-12]


def _by_hand(y, t, x, ps, V, att, m, h):
    """Abadie-Imbens estimator and variance, one observation at a time."""
    n = len(y)
    z = np.column_stack([np.ones(n), x])
    group = {a: np.flatnonzero(t == a) for a in (0, 1)}
    f = ps * (1 - ps)
    units = group[1] if att else np.arange(n)
    K, K2, d = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in units:
        J = _sets(ps, group[1 - t[i]], i, m)
        K[J] += 1 / len(J)
        K2[J] += 1 / len(J) ** 2
        d[i] = (2 * t[i] - 1) * (y[i] - y[J].mean())
    N, tau = len(units), d[units].mean()
    xi2 = np.array([y[_sets(ps, group[t[i]], i, h)].var(ddof=1) for i in range(n)])

    def cov(i, a):
        J = _sets(ps, group[a], i, h)
        return (z[J] - z[J].mean(0)).T @ (y[J] - y[J].mean()) / (len(J) - 1)

    if not att:
        c = sum(f[i] * (cov(i, 1) / ps[i] + cov(i, 0) / (1 - ps[i])) for i in range(n)) / N
        base = ((d - tau) ** 2 + xi2 * (K**2 + 2 * K - K2)).sum() / N**2
        return tau, np.sqrt(base - c @ V @ c)
    c, g = np.zeros(z.shape[1]), np.zeros(z.shape[1])
    for i in range(n):
        level = {}
        for a in (0, 1):
            J = _sets(ps, group[a], i, h + (a == t[i]))
            level[a] = y[J[J != i]].mean()
        other = group[1 - t[i]]
        dist = np.sqrt(((x[other] - x[i]) ** 2).sum(1))
        J = other[dist <= np.sort(dist)[m - 1] + 1e-12]
        g += z[i] * f[i] * ((2 * t[i] - 1) * (y[i] - y[J].mean()) - tau) / N
        c += f[i] * (z[i] * (level[1] - level[0] - tau)
                     + cov(i, 1) + ps[i] / (1 - ps[i]) * cov(i, 0)) / N
    base = (((d - tau) ** 2)[t == 1].sum() + (xi2 * (K**2 - K2)).sum()) / N**2
    return tau, np.sqrt(base - c @ V @ c + g @ V @ g)


@pytest.mark.parametrize("covariates", [["x1", "x2"], ["g", "k"]], ids=["no_ties", "ties"])
@pytest.mark.parametrize("estimand", ["ate", "att"])
@pytest.mark.parametrize(("m", "h"), [(1, 2), (3, 4)])
def test_psm_matches_definition(df, covariates, estimand, m, h):
    d = df.head(300)
    r = vm.psm(d, covariates=covariates, estimand=estimand, n_neighbors=m, nn=h, **KW)
    logit = vm.logit("t ~ " + " + ".join(covariates), d, vcov="iid")
    order = ["Intercept", *covariates]
    tau, se = _by_hand(
        d["y"].to_numpy(), d["t"].to_numpy(dtype=int), d[covariates].to_numpy(),
        r.propensity_score.to_numpy(), logit.vcov().loc[order, order].to_numpy(),
        estimand == "att", m, h)
    assert r.effect == pytest.approx(tau, rel=1e-10)
    assert r.se == pytest.approx(se, rel=1e-6)


@pytest.mark.parametrize("covariates", [["x1", "x2"], ["g", "k"]], ids=["no_ties", "ties"])
@pytest.mark.parametrize("estimand", ["ate", "att"])
def test_psm_weights_reproduce_the_effect(df, covariates, estimand):
    r = vm.psm(df, covariates=covariates, estimand=estimand, **KW)
    w, t, y = r.weights, df["t"] == 1, df["y"]
    gap = np.average(y[t], weights=w[t]) - np.average(y[~t], weights=w[~t])
    assert r.effect == pytest.approx(gap, rel=1e-10)
    assert w[t].sum() == pytest.approx(w[~t].sum())
    assert (r.matched == (w > 0)).all()
    assert r.n_matched == (470 if estimand == "att" else 1000)
    assert r.tidy()["term"].tolist() == [estimand.upper()]
    assert (r.max_matches == 1) == (covariates == ["x1", "x2"])
    assert estimand in r.summary()


def test_psm_formula_names_and_row_order(df):
    a = vm.psm(df, covariates=["x1", "x2"], estimand="att", **KW)
    b = vm.psm(df, outcome="y", formula="t ~ x2 + x1", estimand="atet")
    c = vm.psm(df.sample(frac=1, random_state=0), covariates=["x1", "x2"], estimand="att", **KW)
    assert b.estimand == "att"
    for other in (b, c):
        assert (other.effect, other.se) == pytest.approx((a.effect, a.se), rel=1e-8)
    square = vm.psm(df, outcome="y", formula="t ~ x1 + I(x1**2) + C(k)")
    assert np.isfinite(square.se)
    # Very large covariates, such as squared incomes
    big = vm.psm(df.assign(x1=df["x1"] * 1e5), outcome="y",
                 formula="t ~ x1 + I(x1**2)", estimand="att")
    assert np.isfinite(big.se) and big.se > 0


def test_psm_balance_delegation(df):
    r = vm.psm(df, covariates=["x1", "x2"], **KW)
    data_m = df.assign(_psm_weights_=r.weights)[r.matched]
    direct = _balance(data=data_m, treatment="t", covariates=["x1", "x2"], weights="_psm_weights_")
    pd.testing.assert_frame_equal(r.balance(covariates=["x1", "x2"]), direct)
    raw = vm.balance(df, treatment="t", covariates=["x1", "x2"])
    assert direct["Difference"].abs().max() < raw["Difference"].abs().max() / 3


def test_psm_sensitivity_uses_matched_differences(df):
    from verimetrics import rosenbaum_bounds

    r = vm.psm(df, covariates=["x1", "x2"], estimand="att", **KW)
    ps, t, y = r.propensity_score.to_numpy(), df["t"].to_numpy(), df["y"].to_numpy()
    control = np.flatnonzero(t == 0)
    diffs = [y[i] - y[control[np.argmin(np.abs(ps[control] - ps[i]))]]
             for i in np.flatnonzero(t == 1)]
    pd.testing.assert_frame_equal(r.sensitivity().tidy(), rosenbaum_bounds(diffs).tidy())


def test_psm_caliper_and_common_support(df):
    full = vm.psm(df, covariates=["x1", "x2"], **KW)
    tight = vm.psm(df, covariates=["x1", "x2"], caliper=0.001, **KW)
    assert tight.n_matched < full.n_matched
    assert np.isfinite(tight.se) and (tight.weights == 0).any()
    with pytest.raises(DataError, match="caliper"):
        vm.psm(df, covariates=["x1", "x2"], caliper=1e-15, **KW)

    cs = vm.psm(df, covariates=["x1", "x2"], common_support=True, **KW)
    kept = cs.original_data.index
    assert len(kept) < len(df)
    # The rows kept are matched with their own covariates: the standard error
    # used to take those of other rows.
    order = ["Intercept", "x1", "x2"]
    V = vm.logit("t ~ x1 + x2", df, vcov="iid").vcov().loc[order, order].to_numpy()
    d = df.loc[kept]
    tau, se = _by_hand(d["y"].to_numpy(), d["t"].to_numpy(dtype=int), d[["x1", "x2"]].to_numpy(),
                       cs.propensity_score.to_numpy(), V, False, 1, 2)
    assert (cs.effect, cs.se) == pytest.approx((tau, se), rel=1e-6)


def test_psm_missing_values_and_collinear_covariates(df):
    holes = df.copy()
    holes.loc[:9, "x1"] = np.nan
    holes.loc[10:14, "y"] = np.nan
    with pytest.warns(RowsDroppedWarning, match="15 of 1000"):
        r = vm.psm(holes, covariates=["x1", "x2"], **KW)
    clean = vm.psm(df.loc[15:], covariates=["x1", "x2"], **KW)
    assert (r.effect, r.se) == pytest.approx((clean.effect, clean.se))
    with pytest.warns(CollinearityWarning):
        twice = vm.psm(df.assign(x3=2 * df["x1"]), covariates=["x1", "x2", "x3"], **KW)
    assert twice.se == pytest.approx(vm.psm(df, covariates=["x1", "x2"], **KW).se)


@pytest.mark.parametrize("kwargs", [
    {"estimand": "late"}, {"treatment": "nope"}, {"outcome": "nope"}, {"covariates": ["nope"]},
    {"covariates": []}, {"nn": 1}, {"n_neighbors": 0}, {"caliper": 0}, {"treatment": "x1"},
    {"formula": "t ~ x1"}, {"treatment": None},
])
def test_psm_bad_arguments(df, kwargs):
    with pytest.raises(ValueError):
        vm.psm(df, **{**KW, "covariates": ["x2"], **kwargs})
    with pytest.raises(SpecificationError, match="left side"):
        vm.psm(df, formula="k ~ x1", **KW)


def test_psm_warns_without_overlap(df):
    split = df.assign(t=(df["x1"] > 0).astype(int))
    with pytest.warns(NumericalWarning, match="almost 0 or 1"):
        vm.psm(split, covariates=["x1"], **KW)
