"""The 2.0 call shape: keyword-only options, shared names, convention=, seed=.

Numbers for each option are pinned by the Stata/R parity tests; this file
guards the API itself.
"""

import inspect

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe
from verimetrics.core.convention import resolve_convention

FORMULA_FIRST = [
    "ols", "quantile_reg", "logit", "probit", "mlogit", "poisson", "ologit", "oprobit",
    "tobit", "nbreg", "fe", "iv", "oaxaca", "did", "event_study", "abond", "gmm",
    "robust_reg",
]
DATA_FIRST = [
    "balance", "did_cs", "did_gardner", "did_sa", "cem", "psm", "rdd", "density_test",
    "synth", "ardl_fit", "uecm_fit", "ardl_select_order",
]


@pytest.mark.parametrize("name", FORMULA_FIRST + DATA_FIRST)
def test_options_are_keyword_only(name):
    params = list(inspect.signature(getattr(oe, name)).parameters.values())
    n_pos = 2 if name in FORMULA_FIRST else 1
    assert [p.kind for p in params[:n_pos]] == [inspect.Parameter.POSITIONAL_OR_KEYWORD] * n_pos
    assert all(p.kind in (p.KEYWORD_ONLY, p.VAR_KEYWORD) for p in params[n_pos:]), name


@pytest.mark.parametrize("name", FORMULA_FIRST + DATA_FIRST)
def test_one_name_per_concept(name):
    names = set(inspect.signature(getattr(oe, name)).parameters)
    assert not names & {"y", "cov_type", "vce", "bootstrap_n", "bootstrap_reps",
                        "parity", "vcov_backend", "se_method", "debiased", "robust"}, name


def test_convention_resolver():
    assert resolve_convention("Stata", estimator="x()") == "stata"
    assert resolve_convention("R", estimator="x()") == "r"
    with pytest.raises(ValueError, match="'stata' or 'r'"):
        resolve_convention("fixest", estimator="x()")


def _staggered(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n, T = 120, 6
    cohort = rng.choice([0, 3, 4, 5], size=n)  # 0 = never treated
    ent = np.repeat(np.arange(n), T)
    t = np.tile(np.arange(1, T + 1), n)
    g = np.repeat(cohort, T)
    treat = ((g > 0) & (t >= g)).astype(int)
    y = rng.normal(size=n * T) + 0.3 * t + 2.0 * treat + np.repeat(rng.normal(size=n), T)
    return pd.DataFrame({"entity": ent, "time": t, "cohort": g, "treat": treat, "y": y})


def test_did_cs_cohort_equals_treatment_indicator():
    d = _staggered()
    kw = dict(outcome="y", entity="entity", time="time")
    a = oe.did_cs(d, treatment="treat", **kw)
    b = oe.did_cs(d, cohort="cohort", **kw)
    c = oe.did_cs(d.assign(cohort=d["cohort"].replace(0, np.nan)), cohort="cohort", **kw)
    for r in (b, c):
        npt.assert_allclose(r.att_group_time["att"], a.att_group_time["att"], rtol=0, atol=1e-12)
        npt.assert_allclose(r.att_group_time["se"], a.att_group_time["se"], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="exactly one of"):
        oe.did_cs(d, treatment="treat", cohort="cohort", **kw)


def test_seed_accepts_a_generator():
    d = _staggered(1)
    kw = dict(outcome="y", entity="entity", time="time", cohort="cohort",
              bootstrap=True, reps=20)
    a = oe.did_cs(d, seed=np.random.default_rng(5), **kw)
    b = oe.did_cs(d, seed=np.random.default_rng(5), **kw)
    c = oe.did_cs(d, seed=6, **kw)
    # The bootstrap sets the overall ATT and its SE.
    assert (a.att, a.att_se) == (b.att, b.att_se)
    assert a.att_se != c.att_se
    with pytest.raises(TypeError, match="seed must be"):
        oe.did_cs(d, seed="5", **kw)
