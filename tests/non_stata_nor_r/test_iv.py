"""API / validation tests for ``vm.iv``.

Coefficient and SE parity (nonrobust, robust, HC0-3, one-way cluster,
over-identified, FE) lives in tests/stata/tests/test_stata_iv.py and
tests/r/tests/test_r_iv.py.  HAC is not covered there, so the just-identified
HAC == OLS HAC identity is checked here for both ``hac_adjust`` branches.
"""

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm


@pytest.fixture
def df_iv() -> pd.DataFrame:
    np.random.seed(42)
    n = 500
    z1 = np.random.normal(0, 1, n)
    z2 = np.random.normal(0, 1, n)
    x = 0.5 + 0.8 * z1 + 0.6 * z2 + np.random.normal(0, 0.5, n)
    y = 1.0 + 0.5 * x + np.random.normal(0, 1, n)
    rng = np.random.default_rng(0)
    w = rng.standard_normal(n)
    return pd.DataFrame({"y": y, "x": x, "z1": z1, "z2": z2, "w": w,
                         "firm": np.repeat(np.arange(50), n // 50)})


@pytest.fixture
def df_hac() -> pd.DataFrame:
    np.random.seed(42)
    T = 200
    t = np.arange(T)
    # AR(1) regressor with time-trend outcome so HAC matters
    x = 0.8 * np.random.randn(T)
    x[0] = np.random.randn()
    for i in range(1, T):
        x[i] += 0.6 * x[i - 1]
    z = x.copy()  # just-identified: instrument = regressor
    y = 0.5 + 0.3 * x + 0.1 * np.sin(t * 0.3) + np.random.randn(T) * 0.8
    return pd.DataFrame({"y": y, "x": x, "z": z, "time": t})


def test_iv_result_api(df_iv, tmp_path):
    with pytest.raises(ValueError, match="removed in verimetrics 2.0"):
        vm.iv("y ~ x | z1 + z2", data=df_iv)
    r = vm.iv("y ~ 1 | x ~ z1 + z2", data=df_iv)
    assert list(r.coefficients.index) == ["Intercept", "x"]
    assert r.nobs == len(df_iv)
    tidy = r.tidy()
    assert set(tidy.columns) == {"term", "estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high"}
    assert list(tidy["term"]) == ["Intercept", "x"]
    assert "IV-2SLS" in r.summary()
    assert (r.conf_int["lower"] < r.conf_int["upper"]).all()
    assert r.vcov().shape == (2, 2)

    assert r.first_stage_f.iloc[0] > 10
    fs = r.first_stage()
    assert list(fs["Variable"]) == ["x"]
    assert r.cragg_donald_stat > 0
    assert r.hansen_j_stat >= 0

    with pytest.raises(AttributeError, match="immutable"):
        r.new_attr = 42
    path = tmp_path / "iv_result.json"
    r.export(str(path))
    assert path.exists()

    # new syntax with an exogenous control, and the cluster label
    r = vm.iv("y ~ w | x ~ z1", data=df_iv, cluster="firm")
    assert list(r.coefficients.index) == ["Intercept", "w", "x"]
    assert r.vcov_label == "clustered(firm)"
    assert "clustered(firm)" in r.summary()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vcov": "iid"},
        {"vcov": "robust"},
        {"vcov": "HC2"},  # hand-rolled sandwich overwrites linearmodels SEs
        {"vcov": "HAC", "lags": 2},
        {"entity": "firm"},  # pyfixest FE path (intercept absorbed)
    ],
    ids=["nonrobust", "robust", "hc2", "hac", "fe"],
)
def test_iv_labels_coefficients_by_variable_name(df_iv, kwargs):
    """Coefficients carry formula names, not linearmodels' exog.0/endog (1.4.5)."""
    r = vm.iv("y ~ w | x ~ z1 + z2", data=df_iv, **kwargs)
    expected = ["w", "x"] if "entity" in kwargs else ["Intercept", "w", "x"]
    for labels in (r.coefficients.index, r.std_errors.index, r.conf_int.index,
                   r.vcov().index, r.tidy()["term"]):
        assert list(labels) == expected
    assert list(r.first_stage_f.index) == ["x"]


@pytest.mark.parametrize(
    "formula, kwargs, exc, match",
    [
        ("y ~ x", {}, ValueError, "three-part"),
        ("y ~ 1 | nonexistent ~ z1 + z2", {}, ValueError, "Column.*not found"),
        ("y ~ w | x ~ z1", {"vcov": "cluster"}, ValueError, "cluster"),
        ("y ~ w | x ~ z1", {"cluster": "nope"}, ValueError, "not found"),
        ("y ~ w | x ~ z1", {"cluster": ["firm", "w"]}, NotImplementedError, "multi-way"),
    ],
    ids=["no_pipe", "missing_column", "clustered_without_cluster", "missing_cluster_column",
         "multiway_cluster"],
)
def test_iv_invalid_inputs_raise(df_iv, formula, kwargs, exc, match):
    with pytest.raises(exc, match=match):
        vm.iv(formula, data=df_iv, **kwargs)


@pytest.mark.parametrize("hac_adjust", [False, True])
def test_just_identified_hac_matches_ols(df_hac, hac_adjust):
    # Just-identified IV HAC must reduce to OLS HAC (projection is identity).
    # hac_adjust=False: linearmodels debiased=False vs uncorrected NW in ols();
    # hac_adjust=True: linearmodels debiased=True vs newey_west_cov(adjust=True).
    kw = dict(data=df_hac, vcov="HAC", lags=2, time="time", hac_adjust=hac_adjust)
    r_iv = vm.iv("y ~ 1 | x ~ z", **kw)
    r_ols = vm.ols("y ~ x", **kw)
    np.testing.assert_allclose(
        r_iv.std_errors.values, r_ols.std_errors.values,
        atol=1e-12, rtol=1e-10,
    )


def test_iv_hac_interface(df_hac):
    r = vm.iv("y ~ 1 | x ~ z", data=df_hac, vcov="HAC", lags=3)  # time not required
    assert r.vcov_label == "HAC(3)"
    assert "HAC(3)" in r.summary()
    from_se = np.sqrt(np.diag(r.vcov().values))
    pd.testing.assert_series_equal(
        pd.Series(from_se, index=r.std_errors.index),
        r.std_errors,
        atol=1e-14, rtol=1e-14,
    )
