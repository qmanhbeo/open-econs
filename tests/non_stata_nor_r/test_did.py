import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import open_econs as oe

# The DiD coefficient, nobs and cluster SEs, and balance-table statistics are
# pinned against Stata in tests/stata/tests/test_stata_did.py and
# test_stata_balance.py.


@pytest.fixture
def df_did() -> pd.DataFrame:
    np.random.seed(42)
    n = 200
    treated = np.random.binomial(1, 0.5, n).astype(float)
    post = np.random.binomial(1, 0.5, n).astype(float)
    treat_post = treated * post
    y = 1.0 + 2.0 * treated + 3.0 * post + 5.0 * treat_post + np.random.normal(0, 2, n)
    return pd.DataFrame({
        "y": y,
        "treated": treated,
        "post": post,
        "x1": np.random.normal(0, 1, n),
    })


@pytest.fixture
def df_did_panel() -> pd.DataFrame:
    np.random.seed(42)
    n_entities = 50
    n_periods = 10
    n = n_entities * n_periods
    treated = np.random.binomial(1, 0.5, n).astype(float)
    post = np.random.binomial(1, 0.5, n).astype(float)
    treat_post = treated * post
    y = 1.0 + 2.0 * treated + 3.0 * post + 5.0 * treat_post + np.random.normal(0, 2, n)
    entity = np.repeat(np.arange(n_entities), n_periods)
    time = np.tile(np.arange(n_periods), n_entities)
    return pd.DataFrame({
        "y": y,
        "treated": treated,
        "post": post,
        "time": time,
        "entity": entity,
        "x1": np.random.normal(0, 1, n),
    })


def test_did_result_api(df_did, tmp_path):
    r = oe.did("y ~ treated * post", data=df_did, treatment="treated", post="post")
    assert len(r.coefficients) == 4
    assert r.did_coefficient > 0
    tidy = r.tidy()
    assert set(tidy.columns) == {"Variable", "Coef", "Std Err", "t", "P>|t|", "0.025", "0.975"}
    assert len(tidy) == 4
    assert "Difference-in-Differences" in str(r)
    assert r.vcov().shape == (4, 4)
    with pytest.raises(AttributeError, match="immutable"):
        r.new_attr = 42
    path = tmp_path / "did_result.json"
    r.export(str(path))
    assert path.exists()

    ctx = oe.Context(df_did).did("y ~ treated * post", treatment="treated", post="post")
    assert ctx.did_coefficient == pytest.approx(r.did_coefficient)

    cov = oe.did("y ~ treated * post + x1", data=df_did, treatment="treated", post="post")
    assert len(cov.coefficients) == 5

    cl = oe.did("y ~ treated * post", data=df_did.assign(cl=np.arange(len(df_did)) % 10),
                treatment="treated", post="post", cluster="cl")
    assert cl.cluster_var == "cl"


def test_balance_api(df_did):
    b = oe.balance(df_did, treatment="treated", covariates=["x1"])
    assert "t-statistic" in b.columns
    assert len(b) == 1
    assert b.iloc[0]["Variable"] == "x1"
    assert len(oe.Context(df_did).balance(treatment="treated")) >= 1


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"formula": "y ~ nonexistent * post", "treatment": "nonexistent"}, "Column.*not found"),
        ({"cov_type": "HAC", "lags": None, "time": "time"}, "lags"),
        ({"cov_type": "HAC", "lags": 2, "time": None}, "time"),
    ],
    ids=["missing_column", "hac_requires_lags", "hac_requires_time"],
)
def test_did_invalid_inputs_raise(df_did_panel, kwargs, match):
    kw = {"formula": "y ~ treated * post", "treatment": "treated", **kwargs}
    formula = kw.pop("formula")
    with pytest.raises(ValueError, match=match):
        oe.did(formula, data=df_did_panel, post="post", **kw)


def test_balance_invalid_treatment(df_did):
    with pytest.raises(ValueError, match="exactly 2"):
        oe.balance(df_did, treatment="x1")


@pytest.mark.parametrize("hac_adjust", [False, True])
def test_did_hac_matches_manual_newey_west(df_did_panel, hac_adjust):
    import statsmodels.api as sm
    from formulaic import Formula

    from open_econs.core.cov import _as_int_labels, newey_west_cov

    ms = Formula("y ~ treated * post").get_model_matrix(df_did_panel, na_action="drop")
    y = ms.lhs.values.ravel().astype(float)
    X = ms.rhs.values.astype(float)
    fitted = sm.OLS(y, X).fit(cov_type="nonrobust")
    time_labels = _as_int_labels(df_did_panel.loc[ms.rhs.index, "time"].values)
    V = newey_west_cov(X, fitted.resid, max_lags=2, cluster=time_labels, adjust=hac_adjust)
    manual_se = np.sqrt(np.diag(V))

    kw = dict(data=df_did_panel, treatment="treated", post="post", lags=2, time="time",
              hac_adjust=hac_adjust)
    r = oe.did("y ~ treated * post", cov_type="HAC", **kw)
    npt.assert_allclose(r.std_errors.values, manual_se, rtol=1e-10, atol=1e-12)
    assert r.cov_type == "HAC(2)"

    r_lower = oe.did("y ~ treated * post", cov_type="hac", **kw)
    npt.assert_allclose(r.std_errors.values, r_lower.std_errors.values, rtol=1e-12)

    r_nonr = oe.did("y ~ treated * post", data=df_did_panel, treatment="treated",
                    post="post", cov_type="nonrobust")
    npt.assert_allclose(r.did_coefficient, r_nonr.did_coefficient, rtol=1e-12)
