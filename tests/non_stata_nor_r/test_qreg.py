"""API / validation tests for quantile_reg() (no Stata or R required).

Coefficients and both analytic SE branches (``se_method="stata"`` vs Stata
qreg, ``se_method="ker"`` vs R rq) at tau in {0.25, 0.5}, and bootstrap
coefficients, are pinned in ``tests/stata/tests/test_stata_qreg.py`` and
``tests/r/tests/test_r_qreg.py``. This file covers the result API, argument
validation and bootstrap seeding.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import open_econs as oe


@pytest.fixture(scope="module")
def df_qr() -> pd.DataFrame:
    rng = np.random.default_rng(20260719)
    n = 200
    x1 = rng.normal(0, 1, n)
    x2 = rng.uniform(-2, 2, n)
    eps = rng.standard_t(5, n) * (1 + 0.3 * np.abs(x1))
    y = 1.0 + 2.0 * x1 - 1.5 * x2 + eps
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def test_result_api(df_qr):
    r = oe.quantile_reg("y ~ x1 + x2", df_qr)
    assert isinstance(r, oe.QuantileResult)
    assert r.quantile() == 0.5  # default is the median
    assert r.method == "qreg"
    assert list(r.coefficients.index) == ["Intercept", "x1", "x2"]
    assert r.std_errors.shape == (3,)
    assert r.tidy().shape == (3, 7)
    with pytest.raises(AttributeError):
        r.tau = 0.9

    npt.assert_allclose(r.predict().values, r.fitted_values.values, atol=1e-12)
    newd = pd.DataFrame({"x1": [0.0, 1.0], "x2": [0.0, -1.0]})
    b = r.coefficients
    npt.assert_allclose(r.predict(newd).values,
                        [b["Intercept"], b["Intercept"] + b["x1"] - b["x2"]], atol=1e-10)


@pytest.mark.parametrize("formula, kwargs, exc, match", [
    ("y ~ x1 + x2", {"tau": 0.0}, ValueError, "tau"),
    ("y ~ x1 + x2", {"tau": 1.0}, ValueError, "tau"),
    ("y ~ x1 + x2", {"tau": -0.1}, ValueError, "tau"),
    ("y ~ x1 + x2", {"tau": 1.5}, ValueError, "tau"),
    ("y ~ x1 + x2", {"method": "lasso"}, ValueError, "method"),
    ("y ~ x1 + x2", {"se_method": "rank"}, ValueError, "se_method"),
    ("y ~ x1 + x2", {"cov_type": "HC1"}, ValueError, "cov_type"),
    ("y ~ x1 + nope", {}, Exception, None),
], ids=["tau_0", "tau_1", "tau_neg", "tau_gt1", "method", "se_method", "cov_type",
        "missing_column"])
def test_input_validation(df_qr, formula, kwargs, exc, match):
    with pytest.raises(exc, match=match):
        oe.quantile_reg(formula, df_qr, **kwargs)


def test_bootstrap_seeding(df_qr):
    # Same seed -> identical bootstrap SEs; sqreg with a single tau is
    # numerically bsqreg under the same seed.
    r1 = oe.quantile_reg("y ~ x1 + x2", df_qr, method="bsqreg", seed=7, reps=10)
    r2 = oe.quantile_reg("y ~ x1 + x2", df_qr, method="bsqreg", seed=7, reps=10)
    r_sq = oe.quantile_reg("y ~ x1 + x2", df_qr, method="sqreg", seed=7, reps=10)
    npt.assert_allclose(r1.std_errors.values, r2.std_errors.values, atol=1e-12)
    npt.assert_allclose(r_sq.std_errors.values, r1.std_errors.values, atol=1e-12)
