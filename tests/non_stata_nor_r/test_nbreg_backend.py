"""Backend tests for ``oe.nbreg`` (NB1 / NB2, pooled + FE).

These tests do NOT require Stata or R. They pin the public API contract of the
hand-rolled NB estimator (OE's compute backend for NB, since pyfixest 0.60.0
has no fenegbin): input validation, dispersion handling, FE absorption,
IRR / margins / predict algebra, and the ``vcov_backend`` toggle plumbing.
Cross-tool (Stata/R) parity lives in ``tests/stata/tests/test_stata_nbreg.py``
and ``tests/r/tests/test_r_nbreg.py``.

Tier 1 of the three-tier parity layout (rule 7).
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from open_econs.models.limited.nbreg import nbreg


@pytest.fixture(scope="module")
def df_nb() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 400
    firm = rng.integers(0, 20, n)
    year = rng.integers(2020, 2024, n)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    eta = 0.5 * x1 - 0.3 * x2 + rng.normal(0, 0.4, 20)[firm] + rng.normal(0, 0.2, 4)[year - 2020]
    mu = np.exp(eta)
    y = rng.negative_binomial(n=1, p=mu / (mu + 0.8))
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "firm": firm, "year": year})


@pytest.mark.parametrize("formula, kwargs", [
    ("y ~ x1", {"dispersion": "bogus"}),
    ("y ~ x1 + x2", {"vcov_backend": "bogus"}),
    ("y ~ x1 + x2", {"cov_type": "robust"}),
    ("y ~ 1", {}),
    ("y ~ nope", {}),
], ids=["dispersion", "vcov_backend", "cov_type", "no_regressors", "missing_column"])
def test_input_validation(df_nb, formula, kwargs):
    with pytest.raises(ValueError):
        nbreg(formula, data=df_nb, **kwargs)


def test_dispersion_variants(df_nb):
    """NB2 pooled keeps an intercept and alpha == 1/theta; NB1 with FE absorbs
    the intercept and counts the absorbed levels."""
    r2 = nbreg("y ~ x1 + x2", data=df_nb, dispersion="const")
    assert "Intercept" in r2.coefficients.index
    assert r2.dispersion == "const"
    npt.assert_allclose(r2.theta(), 1.0 / r2.alpha(), rtol=0, atol=1e-12)

    r1 = nbreg("y ~ x1 + x2", data=df_nb, dispersion="mean",
               fixed_effects=["firm", "year"])
    assert "Intercept" not in r1.coefficients.index
    assert r1.dispersion == "mean"
    assert r1.n_absorbed == (df_nb["firm"].nunique() + df_nb["year"].nunique() - 1)

    for r in (r1, r2):
        assert r.alpha() > 0
        assert np.isfinite(r.lnalpha())


def test_vcov_backend_only_rescales_se(df_nb):
    a = nbreg("y ~ x1 + x2", data=df_nb, dispersion="const",
              fixed_effects=["firm", "year"], cluster="firm",
              vcov_backend="fixest")
    b = nbreg("y ~ x1 + x2", data=df_nb, dispersion="const",
              fixed_effects=["firm", "year"], cluster="firm",
              vcov_backend="stata")
    npt.assert_allclose(a.coefficients.values, b.coefficients.values,
                        rtol=0, atol=1e-12)
    assert not np.allclose(a.std_errors.values, b.std_errors.values, atol=1e-6)


def test_irr_margins_predict(df_nb):
    r = nbreg("y ~ x1 + x2", data=df_nb, dispersion="const")
    irr = r.irr()
    npt.assert_allclose(
        irr.loc[irr["Variable"] == "x1", "IRR"].iloc[0],
        np.exp(r.coefficients["x1"]), rtol=0, atol=1e-12)

    mar = r.margins()
    npt.assert_allclose(
        mar.loc[mar["Variable"] == "x1", "dy/dx"].iloc[0],
        r.coefficients["x1"] * r.fitted_values.mean(), rtol=0, atol=1e-9)

    mu = r.predict()
    assert (mu > 0).all()
    npt.assert_allclose(mu.sum(), r.fitted_values.sum(), rtol=0, atol=1e-9)
