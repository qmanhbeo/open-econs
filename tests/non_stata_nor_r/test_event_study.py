import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import matplotlib

matplotlib.use("Agg")  # headless backend: r.plot() must not open a window

import verimetrics as vm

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
    r = vm.event_study(
        "y ~ treated * post + x", data=df_event,
        treatment="treated", post="post", omitted_period=-1,
    )
    assert "x" in r.coefficients.index
    ev = r.event_coefficients.set_index("period")
    # Period -1 is the omitted reference and must not appear as a coefficient.
    assert -1.0 not in ev.index
    # The only post-treatment event period is 0; close to the true ATT of 0.8.
    assert np.isclose(ev.loc[0.0, "estimate"], 0.8, atol=0.3)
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
        (False, {"vcov": "HAC", "lags": None, "time": "time"}, "lags"),
        (False, {"vcov": "HAC", "lags": 2, "time": None}, "time"),
    ],
    ids=["missing_event_column", "hac_requires_lags", "hac_requires_time"],
)
def test_event_study_invalid_inputs_raise(df_event_panel, drop_event_col, kwargs, match):
    df = df_event_panel.drop(columns=["treated_event_time"]) if drop_event_col else df_event_panel
    with pytest.raises(ValueError, match=match):
        vm.event_study("y ~ treated * post", data=df, treatment="treated", post="post", **kwargs)


def test_event_study_hac(df_event_panel):
    kw = dict(data=df_event_panel, treatment="treated", post="post")
    r_hac = vm.event_study("y ~ treated * post", vcov="HAC", lags=2, time="time", **kw)
    r_lower = vm.event_study("y ~ treated * post", vcov="hac", lags=2, time="time", **kw)
    r_nonr = vm.event_study("y ~ treated * post", vcov="iid", **kw)
    assert r_hac.vcov_label == "HAC(2)"
    assert not np.isnan(r_hac.std_errors).any()
    npt.assert_allclose(r_hac.std_errors.values, r_lower.std_errors.values, rtol=1e-12)
    assert not np.allclose(r_hac.std_errors, r_nonr.std_errors, rtol=1e-10)
    npt.assert_allclose(
        r_hac.event_coefficients["estimate"].values,
        r_nonr.event_coefficients["estimate"].values,
        rtol=1e-12,
    )


def test_missing_omitted_period_raises():
    """The baseline period must exist; earlier versions silently swapped in
    the first period, so the reported effects were relative to another
    period than the one asked for."""
    df = pd.DataFrame({"y": np.arange(12.0), "treated": 1, "post": [0, 1] * 6,
                       "treated_event_time": [0, 1, 2] * 4})
    with pytest.raises(vm.SpecificationError, match="omitted_period=-1"):
        vm.event_study("y ~ treated", df, treatment="treated", post="post")
