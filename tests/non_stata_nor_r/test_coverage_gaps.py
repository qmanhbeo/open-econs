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
    assert any("Dropped" in str(m.message) for m in w)
    assert r.nobs == 2


@pytest.mark.parametrize(
    "df, formula, by, exc, match",
    [
        (pd.DataFrame({"y": [np.nan, np.nan], "x": [np.nan, np.nan]}),
         "y ~ x", None, ValueError, "0 rows"),
        (pd.DataFrame({"y": [5.0], "x": [2.0]}),
         "y ~ x", None, RuntimeError, "Singular design matrix"),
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
