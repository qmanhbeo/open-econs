"""API / validation tests for ``oe.ols``.

Coefficient, SE (nonrobust / HC1 / one-way cluster / HAC), R², F, CI and
fitted-value parity lives in ``tests/stata/tests/test_stata_ols.py``; multi-way
cluster and HAC-panel SEs in ``test_robust_se.py``.
"""

import json

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
import statsmodels.api as sm

import verimetrics as oe

FORMULA = "income ~ education + age"


def test_ols_result_api(df_ols, tmp_path):
    r = oe.ols(FORMULA, data=df_ols)
    assert isinstance(r.coefficients, pd.Series)
    assert list(r.coefficients.index) == ["Intercept", "education", "age"]
    assert isinstance(r.coefficients["education"], np.floating)
    assert 0 <= r.r_squared <= 1
    assert r.nobs == len(df_ols)
    assert r.df_resid == r.nobs - r.df_model - 1
    assert r.rhs_formula == "education + age"
    assert r.condition_number > 0
    from verimetrics._version import __version__
    assert r.package_version == __version__
    npt.assert_allclose(oe.reg(FORMULA, data=df_ols).coefficients.values,
                        r.coefficients.values, rtol=0, atol=0)

    tidy = r.tidy()
    assert set(tidy.columns) == {"term", "estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high"}
    assert len(tidy) == 3
    assert list(r.conf_int.columns) == ["lower", "upper"]
    assert (r.conf_int["lower"] < r.conf_int["upper"]).all()

    assert isinstance(repr(r), str)
    s = r.summary()
    for token in ("OLS Regression", "Log-Likelihood", "AIC", "BIC", "Diagnostics",
                  "Condition No.", "Jarque-Bera", "Durbin-Watson", "Ramsey RESET"):
        assert token in s, token
    assert "N/A" not in s.split("Log-Likelihood:")[1].split("\n")[0]
    diag = r.diagnostics_table().set_index("test")
    assert list(diag.columns) == ["statistic", "p_value", "df"]
    for key in ("jarque_bera", "durbin_watson", "breusch_pagan", "ramsey_reset"):
        assert np.isfinite(diag.loc[key, "statistic"])
        pval = diag.loc[key, "p_value"]
        assert pval >= 0 or np.isnan(pval)
    assert not hasattr(r, "diagnostics")

    assert len(r.predict()) == r.nobs
    pred = r.predict(df_ols.head(10))
    assert isinstance(pred, pd.Series) and len(pred) == 10 and pred.name == "predicted"
    pred = r.predict(df_ols[["education", "age"]].iloc[:5])  # newdata without LHS
    assert len(pred) == 5 and pred.name == "predicted"
    with pytest.raises(ValueError, match="Column.*not found"):
        r.predict(newdata=df_ols[["education"]])

    path = tmp_path / "result.json"
    r.export(str(path))
    data = json.loads(path.read_text())
    assert "formula" in data and "results" in data
    r.export(str(tmp_path / "test.csv"))
    assert "estimate" in pd.read_csv(tmp_path / "test.csv").columns
    with pytest.raises(NotImplementedError, match="Only .json"):
        r.export(str(tmp_path / "result.md"))
    with pytest.raises(NotImplementedError, match="export"):
        r.export(str(tmp_path / "test.parquet"))

    with pytest.raises(AttributeError, match="immutable"):
        r.new_attr = 42

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        r.plot()
    finally:
        plt.close("all")


def test_cov_type_labels_and_hypothesis_tests(df_ols):
    assert "cluster(province)" in oe.ols(FORMULA, data=df_ols, cluster="province").vcov_label
    r = oe.ols(FORMULA, data=df_ols, vcov="iid")
    assert r.vcov_label == "nonrobust"
    w = r.wald_test("education = age")
    assert hasattr(w, "pvalue") and hasattr(w, "statistic")
    f = r.f_test("education = age")
    assert hasattr(f, "pvalue") and hasattr(f, "fvalue")


def test_no_intercept_formula(df_ols):
    r = oe.ols("income ~ education + age - 1", data=df_ols)
    assert "Intercept" not in r.coefficients.index
    assert r.df_model == 2
    r = oe.ols("income ~ education - 1", data=df_ols)
    assert len(r.predict(df_ols[["education"]].iloc[:3])) == 3


def test_predict_with_C_factor(df_categorical):
    r = oe.ols("income ~ education + C(region)", data=df_categorical)
    pred = r.predict(df_categorical.head(5))
    assert isinstance(pred, pd.Series) and len(pred) == 5
    assert len(r.predict(df_categorical[["education", "region"]].head(3))) == 3


def test_collinear_regressor_dropped_like_stata(df_collinear):
    # Stata regress / R lm keep the earlier regressor and omit the later one.
    with pytest.warns(oe.CollinearityWarning, match=r"\[x_dup\]"):
        r = oe.ols("y ~ x + x_dup", data=df_collinear)
    assert r.omitted == ("x_dup",)
    assert list(r.coefficients.index) == ["Intercept", "x"]
    ref = oe.ols("y ~ x", data=df_collinear)
    npt.assert_allclose(r.coefficients.values, ref.coefficients.values, rtol=0, atol=1e-12)
    npt.assert_allclose(r.std_errors.values, ref.std_errors.values, rtol=0, atol=1e-12)
    npt.assert_allclose(r.predict(df_collinear).values, ref.predict(df_collinear).values, atol=1e-12)
    assert ref.omitted == ()
    with pytest.raises(oe.CollinearityError, match=r"\[x_dup\]"):
        oe.ols("y ~ x + x_dup", data=df_collinear, collinear="raise")


def test_wls_matches_statsmodels(df_ols):
    w = np.random.default_rng(0).uniform(0.5, 1.5, len(df_ols))
    X = sm.add_constant(df_ols[["education", "age"]])
    sm_r = sm.WLS(df_ols["income"], X, weights=w).fit()
    oe_r = oe.ols(FORMULA, data=df_ols, weights=w, vcov="iid")
    npt.assert_allclose(oe_r.coefficients.values, sm_r.params, rtol=1e-10)
    npt.assert_allclose(oe_r.std_errors.values, sm_r.bse, rtol=1e-8)
    # A column name is equivalent to passing that column's values.
    r_col = oe.ols(FORMULA, data=df_ols, weights="education", vcov="iid")
    r_arr = oe.ols(FORMULA, data=df_ols, weights=df_ols["education"].values,
                   vcov="iid")
    assert r_col.nobs == len(df_ols)
    npt.assert_allclose(r_col.coefficients.values, r_arr.coefficients.values, rtol=1e-12)


@pytest.mark.parametrize("formula, kwargs, match", [
    ("income ~ nonexistent_col", {}, "Column.*not found"),
    (FORMULA, {"cluster": "nonexistent"}, "Cluster column"),
    (FORMULA, {"weights": "nonexistent"}, "not found"),
    (FORMULA, {"weights": np.array([1.0])}, "does not match"),
    (FORMULA, lambda df: {"weights": np.r_[-1.0, np.ones(len(df) - 1)]}, "non-negative"),
], ids=["missing_column", "missing_cluster", "weights_column", "weights_length",
        "weights_negative"])
def test_input_validation(df_ols, formula, kwargs, match):
    if callable(kwargs):
        kwargs = kwargs(df_ols)
    with pytest.raises(ValueError, match=match):
        oe.ols(formula, data=df_ols, **kwargs)
