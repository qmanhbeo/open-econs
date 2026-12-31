import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import matplotlib

matplotlib.use("Agg")  # headless backend: r.plot() must not open a window

import open_econs as oe

# Event-study coefficients, N and df_r are pinned against Stata in
# tests/stata/tests/test_stata_event_study.py.


@pytest.fixture
def df_event() -> pd.DataFrame:
    np.random.seed(11)
    n = 600
    treated = np.random.binomial(1, 0.5, n).astype(float)
    post = np.random.binomial(1, 0.5, n).astype(float)
    x = np.random.normal(0, 1, n)
    # True ATT = 0.8 on the treated group in the post period.
    y = 1.0 + 0.8 * treated * post + 0.3 * x + np.random.normal(0, 0.5, n)
    df = pd.DataFrame(
        {"y": y, "x": x, "treated": treated, "post": post}
    )
    # Event-time relative to treatment for the treated group; NaN for control.
    df["treated_event_time"] = np.where(df["treated"] == 1, df["post"] - 1, np.nan)
    return df


def test_event_study_api(df_event):
    r = oe.event_study(
        "y ~ treated * post + x", data=df_event,
        treatment="treated", post="post", omitted_period=-1,
    )
    assert "x" in r.coefficients.index
    ev = r.event_coefficients.set_index("period")
    # Period -1 is the omitted reference and must not appear as a coefficient.
    assert -1.0 not in ev.index
    # The only post-treatment event period is 0; close to the true ATT of 0.8.
    assert np.isclose(ev.loc[0.0, "coef"], 0.8, atol=0.3)
    r.plot()


@pytest.fixture
def df_event_panel() -> pd.DataFrame:
    np.random.seed(11)
    n_entities = 60
    n_periods = 10
    n = n_entities * n_periods
    treated = np.repeat(np.random.binomial(1, 0.5, n_entities), n_periods).astype(float)
    time = np.tile(np.arange(n_periods), n_entities).astype(float)
    post = np.where(time >= 5, 1.0, 0.0)
    x = np.random.normal(0, 1, n)
    y = 1.0 + 0.8 * treated * post + 0.3 * x + np.random.normal(0, 0.5, n)
    df = pd.DataFrame({
        "y": y, "x": x, "treated": treated,
        "post": post, "time": time,
    })
    event_time = np.where(df["treated"] == 1, df["post"] - 1, np.nan)
    df["treated_event_time"] = np.where(df["treated"] == 1, event_time, np.nan)
    return df


@pytest.mark.parametrize(
    "drop_event_col, kwargs, match",
    [
        (True, {}, None),
        (False, {"cov_type": "HAC", "lags": None, "time": "time"}, "lags"),
        (False, {"cov_type": "HAC", "lags": 2, "time": None}, "time"),
    ],
    ids=["missing_event_column", "hac_requires_lags", "hac_requires_time"],
)
def test_event_study_invalid_inputs_raise(df_event_panel, drop_event_col, kwargs, match):
    df = df_event_panel.drop(columns=["treated_event_time"]) if drop_event_col else df_event_panel
    with pytest.raises(ValueError, match=match):
        oe.event_study("y ~ treated * post", data=df, treatment="treated", post="post", **kwargs)


def test_event_study_hac(df_event_panel):
    kw = dict(data=df_event_panel, treatment="treated", post="post")
    r_hac = oe.event_study("y ~ treated * post", cov_type="HAC", lags=2, time="time", **kw)
    r_lower = oe.event_study("y ~ treated * post", cov_type="hac", lags=2, time="time", **kw)
    r_nonr = oe.event_study("y ~ treated * post", cov_type="nonrobust", **kw)
    assert r_hac.cov_type == "HAC(2)"
    assert not np.isnan(r_hac.std_errors).any()
    npt.assert_allclose(r_hac.std_errors.values, r_lower.std_errors.values, rtol=1e-12)
    assert not np.allclose(r_hac.std_errors, r_nonr.std_errors, rtol=1e-10)
    npt.assert_allclose(
        r_hac.event_coefficients["coef"].values,
        r_nonr.event_coefficients["coef"].values,
        rtol=1e-12,
    )
