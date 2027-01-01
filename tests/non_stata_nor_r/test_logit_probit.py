"""API tests for ``oe.logit`` / ``oe.probit``.

Coefficients, SEs, nobs and average marginal effects are pinned against Stata
in tests/stata/tests/test_stata_logit_probit.py.
"""

import numpy as np
import pandas as pd
import pytest

import open_econs as oe


@pytest.fixture
def df_binary() -> pd.DataFrame:
    np.random.seed(42)
    n = 500
    x1 = np.random.uniform(-1, 1, n)
    x2 = np.random.uniform(-1, 1, n)
    log_odds = 0.5 + 1.2 * x1 - 0.8 * x2
    p = 1 / (1 + np.exp(-log_odds))
    y = (np.random.uniform(0, 1, n) < p).astype(float)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.mark.parametrize("model", ["logit", "probit"])
def test_binary_result_api(df_binary, model):
    fit = getattr(oe, model)
    r = fit("y ~ x1 + x2", data=df_binary)
    assert list(r.coefficients.index) == ["Intercept", "x1", "x2"]
    assert r.model_type == model
    assert model.upper() in r.summary()
    assert set(r.tidy().columns) == {"Variable", "Coef", "Std Err", "z", "P>|z|", "0.025", "0.975"}
    assert r.rhs_formula == "x1 + x2"
    assert r.nobs == len(df_binary)
    assert r.df_resid == r.nobs - r.df_model - 1
    assert 0 <= r.pseudo_r2 <= 1
    assert np.isfinite([r.llf, r.aic, r.bic]).all()
    assert list(r.conf_int.columns) == ["lower", "upper"]
    assert (r.conf_int["lower"] < r.conf_int["upper"]).all()

    m = r.margins()
    assert "dy/dx" in m.columns
    assert len(m) == 2  # margins exclude intercept

    proba = r.predict(proba=True)
    assert len(proba) == len(df_binary)
    assert proba.name == "predicted_proba"
    assert proba.between(0, 1).all()
    assert set(np.unique(r.predict(proba=False).values)).issubset({0, 1})
    assert len(r.predict(newdata=df_binary[["x1", "x2"]].head(10))) == 10

    with pytest.raises(AttributeError, match="immutable"):
        r.new_attr = 42

    ctx = getattr(oe.Context(df_binary), model)("y ~ x1 + x2")
    np.testing.assert_allclose(ctx.coefficients.values, r.coefficients.values)


def test_logit_no_intercept_and_missing_column(df_binary):
    r = oe.logit("y ~ x1 + x2 - 1", data=df_binary)
    assert "Intercept" not in r.coefficients.index
    with pytest.raises(ValueError, match="Column.*not found"):
        oe.logit("y ~ nonexistent", data=df_binary)


@pytest.mark.parametrize("model", ["logit", "probit"])
def test_binary_too_few_rows_is_not_reported_as_collinearity(df_binary, model):
    with pytest.raises(RuntimeError, match="Too few observations: 2 observations for 3"):
        getattr(oe, model)("y ~ x1 + x2", data=df_binary.head(2))


@pytest.mark.parametrize("model", ["logit", "probit"])
def test_binary_outcome_outside_unit_interval_names_column(df_binary, model):
    """Our message replaces statsmodels' "endog must be in the unit interval" (1.4.5)."""
    df = df_binary.assign(y12=df_binary["y"] + 1)  # coded 1/2 instead of 0/1
    with pytest.raises(ValueError, match=r"outcome 'y12' coded 0/1.*\[2\.0\]"):
        getattr(oe, model)("y12 ~ x1 + x2", data=df)
