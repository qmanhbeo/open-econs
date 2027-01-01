"""Backend tests for ``oe.poisson`` (FE-backed Poisson PPML).

These tests do NOT require Stata or R. They pin the public API contract:
input validation, IRR / margins / predict algebra, multi-way clustering, and
the ``vcov_backend`` toggle plumbing. Coefficient and SE parity for both
``vcov_backend`` branches lives in ``tests/stata/tests/test_stata_poisson.py``
and ``tests/r/tests/test_r_poisson.py``.

Tier 1 of the three-tier parity layout (rule 7).
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from open_econs.models.limited.poisson import poisson


@pytest.fixture(scope="module")
def df_poisson() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 300
    firm = rng.integers(0, 15, n)
    year = rng.integers(2020, 2024, n)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    eta = 0.4 * x1 - 0.2 * x2 + rng.normal(0, 0.4, 15)[firm] + rng.normal(0, 0.2, 4)[year - 2020]
    y = rng.poisson(np.exp(eta))
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "firm": firm, "year": year})


@pytest.mark.parametrize("formula, kwargs", [
    ("y ~ x1", {}),
    ("y ~ x1 + x2", {"fixed_effects": ["firm"], "entity": "firm"}),
    ("y ~ x1 + x2", {"fixed_effects": ["firm"], "vcov_backend": "bogus"}),
    ("y ~ x1 + x2", {"fixed_effects": ["firm"], "cov_type": "HC2"}),
    ("y ~ nope", {"fixed_effects": ["firm"]}),
], ids=["requires_fe", "entity_and_fe", "vcov_backend", "cov_type", "missing_column"])
def test_input_validation(df_poisson, formula, kwargs):
    with pytest.raises(ValueError):
        poisson(formula, data=df_poisson, **kwargs)


def test_vcov_backend_only_rescales_se(df_poisson):
    a = poisson("y ~ x1 + x2", data=df_poisson, fixed_effects=["firm", "year"],
                cluster="firm", vcov_backend="fixest")
    b = poisson("y ~ x1 + x2", data=df_poisson, fixed_effects=["firm", "year"],
                cluster="firm", vcov_backend="stata")
    # point estimates identical across toggles
    npt.assert_allclose(a.coefficients.values, b.coefficients.values, rtol=0, atol=1e-12)
    # SEs differ (fixest vs stata convention) -> toggle is doing its job
    assert not np.allclose(a.std_errors.values, b.std_errors.values, atol=1e-6)


def test_multiway_cluster(df_poisson):
    # N-way FE + multi-way cluster must not raise and must return FE.
    r = poisson("y ~ x1 + x2", data=df_poisson, fixed_effects=["firm", "year"],
                cluster=["firm", "year"])
    assert r.n_absorbed > 0
    assert r.fixed_effects == ["firm", "year"]


def test_irr_margins_predict(df_poisson):
    r = poisson("y ~ x1 + x2", data=df_poisson, fixed_effects=["firm", "year"])
    irr = r.irr()
    row = irr["Variable"] == "x1"
    b, se = r.coefficients["x1"], r.std_errors["x1"]
    npt.assert_allclose(irr.loc[row, "IRR"].iloc[0], np.exp(b), rtol=0, atol=1e-12)
    # delta-method SE: irr_se = irr * se
    npt.assert_allclose(irr.loc[row, "Std Err"].iloc[0], np.exp(b) * se, rtol=0, atol=1e-12)
    # CI is the exponentiated coefficient CI
    npt.assert_allclose(irr.loc[row, "0.025"].iloc[0],
                        np.exp(r.conf_int.loc["x1", "lower"]), rtol=0, atol=1e-10)
    npt.assert_allclose(irr.loc[row, "0.975"].iloc[0],
                        np.exp(r.conf_int.loc["x1", "upper"]), rtol=0, atol=1e-10)

    mar = r.margins()
    npt.assert_allclose(mar.loc[mar["Variable"] == "x1", "dy/dx"].iloc[0],
                        r.coefficients["x1"] * r.fitted_values.mean(), rtol=0, atol=1e-9)

    mu = r.predict()
    assert (mu > 0).all()
    npt.assert_allclose(mu.sum(), r.fitted_values.sum(), rtol=0, atol=1e-9)


@pytest.mark.parametrize("cluster", [None, "firm"], ids=["robust", "cluster"])
def test_separated_group_matches_fit_without_it(df_poisson, cluster):
    # A firm whose outcomes are all zero is separated: pyfixest and ppmlhdfe
    # drop it.  The fit must equal one on data without that firm, also when
    # the index is not a RangeIndex (rows are dropped by position).
    df = df_poisson.copy()
    df.loc[df["firm"] == 3, "y"] = 0
    df.index = df.index * 10 + 7
    kw = {"entity": "firm", "vcov_backend": "stata", "cluster": cluster}
    with pytest.warns(Warning):
        r = poisson("y ~ x1 + x2", data=df, **kw)
    ref = poisson("y ~ x1 + x2", data=df[df["firm"] != 3], **kw)
    assert r.nobs == ref.nobs == int((df["firm"] != 3).sum())
    npt.assert_allclose(r.coefficients, ref.coefficients, rtol=0, atol=1e-10)
    npt.assert_allclose(r.std_errors, ref.std_errors, rtol=0, atol=1e-10)
    assert list(r.fitted_values.index) == list(ref.fitted_values.index)
