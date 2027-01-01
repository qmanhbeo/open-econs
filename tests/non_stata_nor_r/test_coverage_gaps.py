import warnings

import numpy as np
import pandas as pd
import pytest

import open_econs as oe


def test_nan_rows_dropped_with_warning():
    df = pd.DataFrame({
        "y": [1.0, 2.0, np.nan, 4.0],
        "x": [10.0, 20.0, 30.0, np.nan],
    })
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = oe.ols("y ~ x", data=df)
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
        (lambda d: oe.ols("y ~ x", data=d), "Dropped 10 of 200 rows due to missing values in: [x]"),
        (lambda d: oe.iv("y ~ 1 | x ~ z", data=d), "Dropped 15 of 200 rows due to missing values in: [x, z]"),
        (lambda d: oe.logit("yb ~ x", data=d), "missing values in: [x]"),
        (lambda d: oe.tobit("y ~ x", data=d), "missing values in: [x]"),
        (lambda d: oe.fe("y ~ x", data=d, entity="g"), "missing values in: [x]"),
        (lambda d: oe.poisson("yc ~ x", data=d, entity="g"), "missing values in: [x]"),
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
         "y ~ x", None, oe.DataError, "Too few observations: 1 observation for 2 parameters"),
        # by column is in data but not in the formula RHS.
        (pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 3.0, 2.0, 5.0],
                       "g": [0.0, 0.0, 1.0, 1.0]}),
         "y ~ x", "g", ValueError, "not found in the design matrix"),
    ],
    ids=["all_nan", "single_observation", "oaxaca_by_not_in_rhs"],
)
def test_degenerate_inputs_raise(df, formula, by, exc, match):
    with pytest.raises(exc, match=match):
        if by is None:
            oe.ols(formula, data=df)
        else:
            oe.oaxaca(formula, data=df, by=by)
