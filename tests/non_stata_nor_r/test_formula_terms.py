"""Every kind of formula term in the linear estimators, against least squares.

``ols`` and ``fe`` used to hand labels such as ``np.log(x)`` or ``a:b`` to
pyfixest, which parsed them again and failed.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from formulaic import Formula

import verimetrics as vm

TERMS = ["a", "a:b", "a*b", "a + a:b", "h:a + b", "C(g)", "C(g):a", "C(g)*a", "np.log(inc)",
         "I(a**2)", "a + I(a**2) + I(a**3)", "Q('odd name') + a", "bs(a, df=4)", "a - 1", "C(g) - 1", "1"]


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    n = 240
    d = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "g": rng.choice(list("xyz"), n), "h": rng.integers(0, 2, n),
                      "firm id": np.arange(n) % 12, "year": np.arange(n) // 12,
                      "odd name": rng.normal(size=n)})
    d["y"] = np.exp(0.2 * d["a"] + rng.normal(size=n))
    return d.assign(inc=np.exp(10 + d["b"]))


def _design(df, lhs, rhs, dummies=()):
    mm = Formula(f"{lhs} ~ {rhs}").get_model_matrix(df)
    X = mm.rhs.astype(float)
    if dummies:
        X = X.drop(columns="Intercept", errors="ignore")
    for i, c in enumerate(dummies):  # the first group keeps every dummy
        X = X.join(pd.get_dummies(df[c], prefix=c, dtype=float).iloc[:, int(i > 0):])
    return mm.lhs.iloc[:, 0].to_numpy(), X


@pytest.mark.parametrize("lhs", ["y", "np.log(y)"])
@pytest.mark.parametrize("rhs", TERMS)
def test_ols_terms(df, lhs, rhs):
    y, X = _design(df, lhs, rhs)
    b = np.linalg.lstsq(X.to_numpy(), y, rcond=None)[0]
    r = vm.ols(f"{lhs} ~ {rhs}", df, cluster="firm id")
    np.testing.assert_allclose(r.coefficients[X.columns], b, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(r.residuals, y - X.to_numpy() @ b, atol=1e-9)


@pytest.mark.parametrize("lhs", ["y", "np.log(y)"])
@pytest.mark.parametrize("rhs", [t for t in TERMS if t not in ("1", "a - 1", "C(g) - 1")])
def test_fe_terms(df, lhs, rhs):
    y, X = _design(df, lhs, rhs, ["firm id", "year"])
    b = pd.Series(np.linalg.lstsq(X.to_numpy(), y, rcond=None)[0], index=X.columns)
    r = vm.fe(f"{lhs} ~ {rhs}", df, entity="firm id", time="year")
    np.testing.assert_allclose(r.coefficients, b[r.coefficients.index], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("fit", [
    lambda d: vm.fe("y ~ a + b", d, entity="firm id"),
    lambda d: vm.fe("y ~ a", d, entity="firm id", time="year", vcov="HC1"),
    lambda d: vm.fe("y ~ a", d, fixed_effects=["firm id", "year"], cluster="g"),
    lambda d: vm.iv("y ~ 1 | a ~ b + h", d, entity="firm id"),
], ids=["entity", "two_way", "list", "iv"])
def test_missing_fixed_effect_drops_the_row(df, fit):
    d = df.copy()
    d["firm id"] = d["firm id"].astype(float)
    d.loc[[3, 50, 77], "firm id"] = np.nan
    with pytest.warns(vm.RowsDroppedWarning, match="3 of 240"):
        r = fit(d)
    clean = fit(d.dropna())
    assert r.nobs == clean.nobs == 237
    np.testing.assert_allclose(r.std_errors, clean.std_errors, rtol=1e-12)
    assert r.rsd == pytest.approx(clean.rsd)


def test_collinearity_warning_ignores_means_and_units(df):
    fine = df.assign(age=40 + 5 * df["a"], income=5e4 + 1e3 * df["b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vm.ols("y ~ age + income", fine)
    near = df.assign(twin=df["a"] + 1e-5 * df["b"])
    with pytest.warns(RuntimeWarning, match="almost collinear"):
        vm.ols("y ~ a + twin", near)
