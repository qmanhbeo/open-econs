"""Unit / consistency tests for ``vm.robust_reg`` (no Stata/R ground truth).

These tests exercise the estimator directly: toggle validation, the
pure-Python Stata ``rreg`` default branch, robustness-weight properties
(outliers down-weighted toward zero), and the result API.  Fixture parity for both
branches lives in ``tests/r/tests/test_r_rreg.py`` (``convention="r"`` vs R
``MASS::rlm``) and ``tests/stata/tests/test_stata_rreg.py`` (Stata ``rreg``);
an optional live-R cross-check below runs only where R/MASS is installed.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from tests.r.r_runner import R_INPUTS_DIR


def _make_data(seed: int = 1, n_out: int = 8, n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1.5, n)
    x2 = rng.normal(2, 2.0, n)
    y = 1.0 + 2.5 * x1 - 1.3 * x2 + rng.normal(0, 1.0, n)
    out = rng.choice(n, n_out, replace=False)
    y[out] += rng.choice([-1, 1], n_out) * rng.uniform(8, 15, n_out)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


FORMULA = "y ~ x1 + x2"


@pytest.mark.parametrize(
    "kwargs",
    [{"method": "lts"}, {"convention": "splus"}],
    ids=["method", "convention"],
)
def test_invalid_toggle_raises(kwargs):
    with pytest.raises(ValueError):
        vm.robust_reg(FORMULA, data=_make_data(), **kwargs)


@pytest.mark.parametrize(
    "convention, method", [("r", "huber"), ("STATA", "mm")],
)
def test_toggles_are_recorded(convention, method):
    r = vm.robust_reg(FORMULA, data=_make_data(), convention=convention, method=method)
    assert (r.convention, r.method) == (convention.lower(), method)
    assert r.call["convention"] == convention.lower()
    assert np.isfinite(r.coefficients.values).all()


def test_stata_branch_downweights_outliers():
    """Bisquare weights live in [0, 1]; an extreme outlier gets ~0 weight
    (or is dropped by rreg's Cook's D > 1 screen -> NaN) and does not move
    the fit."""
    df = _make_data()
    r_clean = vm.robust_reg(FORMULA, data=df, convention="stata")
    w = r_clean.weights.values
    assert np.all(w >= -1e-12) and np.all(w <= 1.0 + 1e-12)
    assert np.median(w) > 0.8

    df_out = df.copy()
    df_out.loc[0, "y"] += 1e4
    r = vm.robust_reg(FORMULA, data=df_out, convention="stata")
    w0 = r.weights.iloc[0]
    assert np.isnan(w0) or w0 < 1e-3
    assert np.allclose(r.coefficients.values, r_clean.coefficients.values, atol=1e-2)


def test_result_api():
    df = _make_data()
    r = vm.robust_reg(FORMULA, data=df)
    assert (r.convention, r.vcov_type) == ("stata", "robust")  # default branch
    npt.assert_allclose(r.predict().values, r.fitted_values.values, atol=1e-8)
    new = pd.DataFrame({"x1": [0.0, 1.0], "x2": [2.0, -1.0]})
    expected = (
        r.coefficients["(Intercept)"]
        + new["x1"].values * r.coefficients["x1"]
        + new["x2"].values * r.coefficients["x2"]
    )
    npt.assert_allclose(r.predict(newdata=new).values, expected, atol=1e-8)
    assert list(r.tidy().columns) == [
        "term", "estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high",
    ]
    s = r.summary()
    assert "Robust Regression" in s and "M-estimate scale" in s
    assert r.scale > 0 and len(r.weights) == len(df)
    with pytest.raises(AttributeError):
        r.coefficients = r.coefficients


@pytest.mark.skipif(
    not __import__("verimetrics.core._rlm_r", fromlist=["r_available"]).r_available(),
    reason="optional live-R cross-check (R/MASS::rlm not installed)",
)
def test_mm_coef_matches_live_rlm():
    from verimetrics.core._rlm_r import rlm_fit
    import tempfile
    from pathlib import Path

    df = pd.read_csv(R_INPUTS_DIR / "rreg_input.csv")
    r = vm.robust_reg(FORMULA, data=df, method="mm", convention="r")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "inp.csv"
        df.to_csv(p, index=False)
        fit = rlm_fit(FORMULA, str(p), method="MM", acc=1e-6)
    npt.assert_allclose(r.coefficients.values, np.asarray(fit["b"]), atol=1e-6)
