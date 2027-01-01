import warnings

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm


def test_nan_rows_dropped_with_warning():
    df = pd.DataFrame({
        "y": [1.0, 2.0, np.nan, 4.0],
        "x": [10.0, 20.0, 30.0, np.nan],
    })
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = vm.ols("y ~ x", data=df)
    assert any("Dropped 2 of 4 rows" in str(m.message) and "[x, y]" in str(m.message)
               for m in w)
    assert r.nobs == 2


@pytest.fixture
def df_with_gaps() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 200
    z = rng.normal(size=n)
    x = z + rng.normal(size=n)
    y = 1 + x + rng.normal(size=n)
    df = pd.DataFrame({
        "y": y, "x": x, "z": z, "g": np.arange(n) % 10,
        "yb": (y > 1).astype(int), "yc": rng.poisson(2, size=n),
    })
    df.loc[:9, "x"] = np.nan  # regressor gaps
    df.loc[10:14, "z"] = np.nan  # instrument gaps (IV only)
    return df


@pytest.mark.parametrize(
    "call, expected",
    [
        (lambda d: vm.ols("y ~ x", data=d), "Dropped 10 of 200 rows due to missing values in: [x]"),
        (lambda d: vm.iv("y ~ 1 | x ~ z", data=d), "Dropped 15 of 200 rows due to missing values in: [x, z]"),
        (lambda d: vm.logit("yb ~ x", data=d), "missing values in: [x]"),
        (lambda d: vm.tobit("y ~ x", data=d), "missing values in: [x]"),
        (lambda d: vm.fe("y ~ x", data=d, entity="g"), "missing values in: [x]"),
        (lambda d: vm.poisson("yc ~ x", data=d, entity="g"), "missing values in: [x]"),
    ],
    ids=["ols", "iv_counts_instruments", "logit", "tobit", "fe", "poisson"],
)
def test_dropped_rows_warning_names_columns(df_with_gaps, call, expected):
    """The warning names the columns with gaps instead of printing [] (1.4.5)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        call(df_with_gaps)
    messages = [str(m.message) for m in w if "Dropped" in str(m.message)]
    assert len(messages) == 1 and expected in messages[0]


@pytest.mark.parametrize(
    "df, formula, by, exc, match",
    [
        (pd.DataFrame({"y": [np.nan, np.nan], "x": [np.nan, np.nan]}),
         "y ~ x", None, ValueError, "0 rows"),
        (pd.DataFrame({"y": [5.0], "x": [2.0]}),
         "y ~ x", None, vm.DataError, "Too few observations: 1 observation for 2 parameters"),
    ],
    ids=["all_nan", "single_observation"],
)
def test_degenerate_inputs_raise(df, formula, by, exc, match):
    with pytest.raises(exc, match=match):
        if by is None:
            vm.ols(formula, data=df)
        else:
            vm.oaxaca(formula, data=df, by=by)


def test_fe_keeps_singleton_groups():
    """Entities seen once stay in the sample, as in Stata xtreg and R fixest
    (they used to crash fe because pyfixest drops them by default).  The
    iid standard error equals the dummy-variable regression's."""
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(1)
    df = pd.DataFrame({"id": np.r_[np.repeat(np.arange(50), 5), np.arange(50, 100)]})
    df["x"] = rng.normal(size=len(df))
    df["y"] = df["x"] + rng.normal(size=len(df))
    m = vm.fe("y ~ x", data=df, entity="id", vcov="iid")
    lsdv = smf.ols("y ~ x + C(id)", data=df).fit()
    assert m.nobs == len(df)
    np.testing.assert_allclose(m.coefficients["x"], lsdv.params["x"], rtol=1e-10)
    np.testing.assert_allclose(m.std_errors["x"], lsdv.bse["x"], rtol=1e-10)
