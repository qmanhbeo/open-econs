"""Public-API tests for the linear GMM estimator ``oe.gmm`` / ``GMMResult``.

Coefficients, SEs (exactly/over-identified, one/two-step, robust, cluster, HAC,
``weight``/``hac_weighting``/``windmeijer`` toggles) and the Hansen J statistic
are pinned against Stata and R in ``tests/stata/tests/test_stata_gmm.py`` and
``tests/r/tests/test_r_gmm.py``.  This file covers what those do not: the
Hansen J p-value / exact-identification convention, argument validation, the
``hac_adjust`` toggle, the HAC exact-identification step invariance and the
result-class interface.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import open_econs as oe


# ── fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def exactly_identified():
    """1 endogenous regressor, 1 instrument, intercept -- L == p."""
    rng = np.random.default_rng(20240711)
    n = 400
    z = rng.normal(0, 1, n)
    x = 0.5 + 0.8 * z + rng.normal(0, 0.5, n)
    y = 1.0 + 0.5 * x + rng.normal(0, 1, n)
    return pd.DataFrame({"y": y, "x": x, "z": z})


@pytest.fixture
def overidentified():
    """1 endogenous regressor, 2 instruments, intercept -- L = 3 > p = 2."""
    rng = np.random.default_rng(101)
    n = 600
    z1 = rng.normal(0, 1, n)
    z2 = rng.normal(0, 1, n)
    x = 0.5 + 0.5 * z1 + 0.5 * z2 + rng.normal(0, 1, n)  # relevant instruments
    u = rng.normal(0, 1, n)                              # valid: u ⊥ (z1, z2)
    y = 1.0 + 1.0 * x + u
    return pd.DataFrame({"y": y, "x": x, "z1": z1, "z2": z2})


@pytest.fixture
def clustered():
    """Genuine within-cluster error correlation; x shares a cluster component
    with a valid instrument z so identification leans on between-cluster
    variation (where the cluster random effect lives)."""
    rng = np.random.default_rng(7)
    n_cl, m = 40, 25
    n = n_cl * m
    cid = np.repeat(np.arange(n_cl), m)
    b = rng.normal(0, 1, n_cl)   # cluster component shared by x and z
    a = rng.normal(0, 1, n_cl)   # cluster random effect in the error
    b_i, a_i = b[cid], a[cid]
    x = b_i + rng.normal(0, 1, n)
    z = b_i + rng.normal(0, 1, n)
    u = a_i + rng.normal(0, 1, n)
    y = 1.0 + 2.0 * x + u
    return pd.DataFrame({"y": y, "x": x, "z": z, "cid": cid})


# ── Hansen J p-value convention ─────────────────────────────────────────────

def test_hansen_j_pvalue(exactly_identified, overidentified):
    r = oe.gmm("y ~ 1 | x ~ z", data=exactly_identified, step="two-step", cov_type="robust")
    assert r.hansen_j_dof == 0
    assert np.isnan(r.hansen_j_pvalue)

    r = oe.gmm("y ~ 1 | x ~ z1 + z2", data=overidentified, step="two-step",
               cov_type="robust")
    assert r.hansen_j_dof == 1
    assert r.hansen_j_pvalue == pytest.approx(stats.chi2.sf(r.hansen_j, 1), rel=1e-10)


# ── argument validation ────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"cov_type": "cluster"}, None),
        ({"cov_type": "robust", "cluster": "cid"},
         "cluster= is only used when cov_type='cluster'"),
    ],
    ids=["cluster_requires_cluster_arg", "cluster_arg_unused_with_robust"],
)
def test_cluster_argument_validation(clustered, kwargs, match):
    with pytest.raises(ValueError, match=match):
        oe.gmm("y ~ 1 | x ~ z", data=clustered, **kwargs)


# ── HAC ─────────────────────────────────────────────────────────────────────

def test_hac_toggles_and_interface(clustered):
    hac = dict(cov_type="HAC", time="z", cluster="cid")
    one = oe.gmm("y ~ 1 | x ~ z", data=clustered, step="one-step", lags=2, **hac)
    two = oe.gmm("y ~ 1 | x ~ z", data=clustered, step="two-step", lags=2, **hac)
    # exactly identified: step does not matter for either point estimate or HAC SE
    assert np.allclose(one.coefficients.values, two.coefficients.values, atol=1e-10)
    assert np.allclose(one.std_errors.values, two.std_errors.values, rtol=1e-8)
    assert two.cov_type == "HAC(2)"
    assert "HAC" in two.summary()
    assert np.allclose(np.diag(two.vcov()), two.std_errors.values ** 2)

    # hac_adjust=True applies the N/(N-K) inflation (both toggle branches covered)
    r_no = oe.gmm("y ~ 1 | x ~ z", data=clustered, step="one-step", lags=1,
                  hac_adjust=False, **hac)
    r_adj = oe.gmm("y ~ 1 | x ~ z", data=clustered, step="one-step", lags=1,
                   hac_adjust=True, **hac)
    assert (r_adj.std_errors > r_no.std_errors).all()


# ── result-class interface ──────────────────────────────────────────────────

def test_result_interface(exactly_identified, tmp_path):
    r = oe.gmm("y ~ 1 | x ~ z", data=exactly_identified, step="two-step", cov_type="robust")

    t = r.tidy()
    assert list(t.columns) == [
        "Variable", "Coef", "Std Err", "z", "P>|z|", "0.025", "0.975",
    ]
    assert list(t["Variable"]) == ["Intercept", "x"]
    assert "Hansen J" in r.summary()

    v = r.vcov()
    assert v.shape == (2, 2)
    assert np.allclose(np.diag(v), r.std_errors.values ** 2)

    for name in ("gmm.csv", "gmm.json"):
        r.export(str(tmp_path / name))
        assert (tmp_path / name).exists()

    with pytest.raises(AttributeError):
        r.coefficients = pd.Series([1.0, 2.0], index=["Intercept", "x"])
