"""Regression checks for ordering data supplied by TimeSeriesContext."""

import numpy as np
import pandas as pd
import pytest

import open_econs as oe


@pytest.fixture
def chronological():
    rng = np.random.default_rng(17)
    x = rng.normal(size=120).cumsum()
    y = 0.8 * x + rng.normal(size=len(x))
    frame = pd.DataFrame({"date": pd.date_range("2000-01-01", periods=len(x)), "x": x, "y": y})
    return frame.set_index("date", drop=False)


def test_shuffled_context_matches_chronological_fits(chronological):
    shuffled = chronological.sample(frac=1, random_state=9)
    original = shuffled.copy(deep=True)
    context = oe.TimeSeriesContext(shuffled, time="date")

    assert context.adf("y", lags=1).stat == oe.adf(chronological["y"], lags=1).stat

    actual_var = context.var_fit(["y", "x"], lags=1)
    expected_var = oe.var_fit(chronological[["y", "x"]], lags=1)
    pd.testing.assert_frame_equal(actual_var.tidy(), expected_var.tidy(), check_exact=True)

    actual_ardl = context.ardl_fit("y", exog="x", lags=1, order=1)
    expected_ardl = oe.ardl_fit(chronological, "y", exog="x", lags=1, order=1)
    pd.testing.assert_frame_equal(actual_ardl.tidy(), expected_ardl.tidy(), check_exact=True)

    pd.testing.assert_frame_equal(shuffled, original)


def test_context_without_time_uses_row_order(chronological):
    shuffled = chronological.sample(frac=1, random_state=9)
    context = oe.TimeSeriesContext(shuffled)
    assert context.adf("y", lags=1).stat == oe.adf(shuffled["y"], lags=1).stat


def test_explicit_inputs_use_their_own_order(chronological):
    context = oe.TimeSeriesContext(chronological, time="absent")
    explicit = chronological.sample(frac=1, random_state=9).reset_index(drop=True)
    for series in (explicit["y"], explicit["y"].to_numpy()):
        assert context.adf(series, lags=1).stat == oe.adf(series, lags=1).stat

    for matrix in (explicit[["y", "x"]], explicit[["y", "x"]].to_numpy()):
        pd.testing.assert_frame_equal(
            context.var_fit(matrix, lags=1).tidy(),
            oe.var_fit(matrix, lags=1).tidy(),
            check_exact=True,
        )


def test_missing_time_column_raises(chronological):
    context = oe.TimeSeriesContext(chronological, time="absent")
    with pytest.raises(KeyError, match="Time column 'absent' not found"):
        context.adf("y", lags=1)


@pytest.mark.parametrize("problem", ["missing", "duplicate"])
def test_invalid_time_values_raise_before_fit(chronological, problem):
    frame = chronological.reset_index(drop=True)
    frame.loc[0, "date"] = pd.NaT if problem == "missing" else frame.loc[1, "date"]
    context = oe.TimeSeriesContext(frame, time="date")
    with pytest.raises(ValueError, match=f"Time column 'date' has {problem} values"):
        context.var_fit(["y", "x"], lags=1)
