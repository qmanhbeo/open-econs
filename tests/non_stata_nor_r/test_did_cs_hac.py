"""HAC support for ``did_cs()`` -- validation floor only.

IMPORTANT (honesty bar): staggered-DiD HAC inference is a *contested* area and
no canonical Stata/R reference implements it. ``cov_type="HAC"`` on
``did_cs()`` is a documented **project convention** (Newey-West temporal
correction on the aggregated influence function), NOT externally validated.
These tests therefore assert only the *internal-consistency* floor:

  (a) ``lags=0`` HAC reduces exactly to the cluster-robust SE;
  (b) HAC SE is finite and non-negative (factor floored at 0) and warns that
      the option is experimental, for both the default and ``method="reg"``;
  (c) an invalid ``cov_type`` raises a clear ``ValueError``;
  (d) ``cov_type="HAC"`` without ``lags`` raises a clear ``ValueError``.

They do NOT assert parity with any external estimator. See
``open_econs.models.causal.did_cs`` for the full caveat.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import open_econs as oe


def _sim_staggered(tau=2.0, n=200, T=6, seed=0):
    rng = np.random.default_rng(seed)
    ent = np.repeat(np.arange(n), T)
    t = np.tile(np.arange(T), n)
    adopt = rng.choice([1, 3, 5, 99], size=n, p=[0.3, 0.3, 0.3, 0.1])
    treat = np.zeros(n * T)
    for e in range(n):
        for j in range(T):
            idx = e * T + j
            treat[idx] = 1.0 if adopt[e] <= j and adopt[e] < 99 else 0.0
    mu = rng.normal(0, 1, size=n)
    time_fe = rng.normal(0, 0.5, size=T)
    y = mu[ent] + time_fe[t] + tau * treat + rng.normal(0, 1, size=n * T)
    return pd.DataFrame({"y": y, "entity": ent, "time": t, "treat": treat})


def _fit(df, **kw):
    return oe.did_cs(df, y="y", entity="entity", time="time", treatment="treat", **kw)


def test_hac_lags0_equals_cluster_se():
    df = _sim_staggered(seed=1)
    base = _fit(df, cov_type="cluster")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hac = _fit(df, cov_type="HAC", lags=0)
    assert hac.cov_type == "HAC"
    assert base.att_se == hac.att_se


@pytest.mark.parametrize("method", [None, "reg"])
def test_hac_finite_nonnegative_and_warns(method):
    df = _sim_staggered(seed=2)
    kw = {} if method is None else {"method": method}
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        hac = _fit(df, cov_type="HAC", lags=2, **kw)
    assert any(
        issubclass(w.category, UserWarning) and "HAC" in str(w.message)
        for w in record
    )
    assert hac.att_se >= 0.0
    assert np.isfinite(hac.att_se)


@pytest.mark.parametrize(
    "kwargs, needle",
    [({"cov_type": "hacx"}, "cov_type"), ({"cov_type": "HAC"}, "lags")],
    ids=["invalid_cov_type", "hac_without_lags"],
)
def test_invalid_hac_args_raise(kwargs, needle):
    with pytest.raises(ValueError) as e:
        _fit(_sim_staggered(seed=4), **kwargs)
    assert needle in str(e.value)
