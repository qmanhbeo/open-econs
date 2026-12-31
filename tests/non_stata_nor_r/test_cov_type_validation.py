"""Tests for the shared ``cov_type`` validation helper (core/cov_type.py).

Covers the two flagged cross-estimator inconsistencies:

1. Clear, consistent open-econs-native ``ValueError`` for any invalid
   ``cov_type`` (instead of an opaque statsmodels/linearmodels error or a
   silent fallback to a default).
2. The ``"hac"`` (any mixed case) alias for ``"HAC"`` wherever ``"HAC"`` is
   already a valid option (ols/fe/nls/driscoll_kraay), and a *clear error*
   (not silent misbehavior) everywhere else.

Every estimator that accepts ``cov_type`` is exercised: invalid raises, the
``"hac"`` alias gives identical SEs to ``"HAC"`` where supported, and
previously-valid values are confirmed unchanged.
"""

import numpy as np
import pandas as pd
import pytest

import open_econs as oe


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #
def _cross(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = 1.0 + 2.0 * x + 0.5 * z + rng.normal(size=n)
    g = rng.integers(0, 5, size=n)
    return pd.DataFrame({"y": y, "x": x, "z": z, "g": g})


def _panel(n_ent: int = 20, n_t: int = 10, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ent = np.repeat(np.arange(n_ent), n_t)
    t = np.tile(np.arange(n_t), n_ent)
    x = rng.normal(size=n_ent * n_t)
    z = rng.normal(size=n_ent * n_t)
    y = 1.0 + 2.0 * x + 0.5 * z + rng.normal(size=n_ent * n_t)
    return pd.DataFrame({"y": y, "x": x, "z": z, "entity": ent, "time": t})


def _binary(n: int = 200, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-(0.3 * x + 0.7 * z)))
    y = (rng.uniform(size=n) < p).astype(int)
    return pd.DataFrame({"y": y, "x": x, "z": z})


def _multiclass(n: int = 300, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = rng.choice(["a", "b", "c"], size=n, p=[0.4, 0.35, 0.25])
    return pd.DataFrame({"y": y, "x": x, "z": z})


# --------------------------------------------------------------------------- #
# Shared assertions
# --------------------------------------------------------------------------- #
def _assert_clear_error(estimator_name: str, exc: Exception) -> None:
    msg = str(exc)
    assert estimator_name in msg, f"error must name the estimator: {msg!r}"
    assert "Accepted values" in msg, f"error must list accepted values: {msg!r}"


_PANEL_CTX = None


def _ctx():
    global _PANEL_CTX
    if _PANEL_CTX is None:
        _PANEL_CTX = oe.PanelContext(_panel(), entity="entity", time="time")
    return _PANEL_CTX


def _did(ct, **kw):
    return oe.did("y ~ x * z", data=_cross(), treatment="x", post="z", cov_type=ct, **kw)


def _event_study(ct, **kw):
    df = _cross()
    df["x_event_time"] = df["z"].astype(int)
    return oe.event_study("y ~ x", data=df, treatment="x", post="z", cov_type=ct, **kw)


_NLS_START = {"a": 1.0, "c": 0.0}

# estimator name in the error message -> callable(cov_type)
_FITTERS = {
    "ols()": lambda ct, **kw: oe.ols("y ~ x + z", data=_cross(), cov_type=ct, **kw),
    "fe()": lambda ct, **kw: oe.fe("y ~ x + z", data=_panel(), entity="entity",
                                   time="time", cov_type=ct, **kw),
    "nls()": lambda ct, **kw: oe.nls("y ~ a*x + c", _cross(), _NLS_START, cov_type=ct, **kw),
    "iv()": lambda ct, **kw: oe.iv("y ~ 1 | x ~ z", data=_cross(), cov_type=ct, **kw),
    "gmm()": lambda ct, **kw: oe.gmm("y ~ 1 | x ~ z", data=_cross(), cov_type=ct, **kw),
    "mlogit()": lambda ct, **kw: oe.mlogit("y ~ x + z", data=_multiclass(), cov_type=ct, **kw),
    "logit()": lambda ct, **kw: oe.logit("y ~ x + z", data=_binary(), cov_type=ct, **kw),
    "probit()": lambda ct, **kw: oe.probit("y ~ x + z", data=_binary(), cov_type=ct, **kw),
    "did()": _did,
    "event_study()": _event_study,
    "PanelContext.pooled()": lambda ct, **kw: _ctx().pooled("y ~ x + z", cov_type=ct, **kw),
    "PanelContext.re()": lambda ct, **kw: _ctx().re("y ~ x + z", cov_type=ct, **kw),
    "PanelContext.driscoll_kraay()": lambda ct, **kw: _ctx().driscoll_kraay(
        "y ~ x + z", cov_type=ct, **kw),
}


@pytest.mark.parametrize(
    "name, cov_type",
    [
        ("ols()", "bogus"),
        ("fe()", "nonsense"),
        ("nls()", "garbage"),
        ("iv()", "bogus"),  # no silent fallback to a default
        ("gmm()", "weird"),
        ("mlogit()", "bad"),
        ("mlogit()", "hac"),  # HAC unsupported -> clear error
        ("logit()", "bad"),
        ("probit()", "bad"),
        ("probit()", "HAC"),
        ("did()", "junk"),
        ("event_study()", "junk"),
        ("PanelContext.pooled()", "bogus"),
        ("PanelContext.pooled()", "hac"),
        ("PanelContext.re()", "bogus"),
        ("PanelContext.re()", "HAC"),
        ("PanelContext.driscoll_kraay()", "robust"),
    ],
)
def test_invalid_cov_type_raises_clear_error(name, cov_type):
    with pytest.raises(ValueError) as e:
        _FITTERS[name](cov_type)
    _assert_clear_error(name, e.value)


@pytest.mark.parametrize(
    "name, kwargs, label",
    [
        ("ols()", {"lags": 1, "time": "g"}, "HAC(1)"),
        ("fe()", {"lags": 1}, None),
        ("nls()", {"max_lags": 1, "time": "g"}, None),
        ("iv()", {"lags": 2}, "HAC(2)"),  # time not required for iv
        ("gmm()", {"lags": 1, "time": "g"}, "HAC(1)"),
        ("PanelContext.driscoll_kraay()", {"lags": 1}, None),
    ],
)
def test_hac_alias_equals_HAC(name, kwargs, label):
    fit = _FITTERS[name]
    r_upper = fit("HAC", **kwargs)
    for alias in ("hac", "Hac"):
        r_alias = fit(alias, **kwargs)
        assert np.allclose(r_upper.std_errors.values, r_alias.std_errors.values)
        if label is not None:
            assert r_alias.cov_type == label
    if name == "PanelContext.driscoll_kraay()":
        # "kernel" and "HAC" are aliases for the same estimator.
        r_kernel = fit("kernel", **kwargs)
        assert np.allclose(r_upper.std_errors.values, r_kernel.std_errors.values)


_SAME = ("nonrobust", "HC0", "HC1", "HC2", "HC3")


@pytest.mark.parametrize(
    "name, cases",
    [
        ("ols()", [(ct, {}, ct) for ct in _SAME]),
        ("nls()", [(ct, {}, ct) for ct in _SAME]
         + [("cluster", {"cluster": "g"}, "cluster")]),  # relabelled cluster(<groups>)
        ("iv()", [("kernel", {}, "kernel"), ("HC2", {}, "HC2")]),
        ("gmm()", [("robust", {}, "robust"),
                   ("cluster", {"cluster": "g"}, "cluster"),
                   ("HAC", {"lags": 1, "time": "g", "cluster": "g"}, "HAC(1)")]),
        ("mlogit()", [(ct, {}, ct) for ct in _SAME]),
        ("logit()", [("HC2", {}, "HC2")]),
        ("did()", [(ct, {}, ct) for ct in _SAME] + [("robust", {}, "HC2")]),
        ("event_study()", [("robust", {}, "HC2")]),
        # pooled may relabel to cluster(entity); only assert that it runs.
        ("PanelContext.pooled()", [(ct, {}, None) for ct in ("unadjusted",) + _SAME]),
        ("PanelContext.re()", [(ct, {}, ct)
                               for ct in ("unadjusted", "robust", "kernel", "clustered")]),
    ],
)
def test_valid_values_unchanged(name, cases):
    for ct, kwargs, label in cases:
        r = _FITTERS[name](ct, **kwargs)
        if label is None:
            assert r.coefficients is not None
        elif name == "nls()" and ct == "cluster":
            assert label in r.cov_type
        else:
            assert r.cov_type == label


@pytest.mark.parametrize(
    "name, kwargs, needle",
    [
        ("iv()", {}, "lags"),
        ("gmm()", {}, "lags"),
        ("gmm()", {"lags": 1}, "time"),
    ],
)
def test_hac_missing_required_args(name, kwargs, needle):
    with pytest.raises(ValueError) as e:
        _FITTERS[name]("HAC", **kwargs)
    assert needle in str(e.value)
