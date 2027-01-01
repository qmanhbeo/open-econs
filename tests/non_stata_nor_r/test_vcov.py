"""The shared ``vcov=`` argument (2.0): one vocabulary, robust defaults.

Numbers for each setting are pinned by the Stata/R parity tests; this file
checks what they don't: the resolver's spellings and errors, the default each
estimator reports, and the robust-default conventions that tie estimators
together.
"""

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe
from verimetrics.core.vcov import resolve_vcov

LINEAR = {"iid", "HC0", "HC1", "HC2", "HC3", "cluster", "HAC"}


@pytest.mark.parametrize(
    "vcov, cluster, expected",
    [
        (None, None, "HC1"),
        (None, "g", "cluster"),
        ("Robust", None, "HC1"),
        ("hetero", None, "HC1"),
        ("nonrobust", None, "iid"),
        ("IID", None, "iid"),
        ("hc3", None, "HC3"),
        ("Clustered", "g", "cluster"),
        ("nw", None, "HAC"),
        ("hac", "g", "HAC"),  # panel HAC groups by cluster
    ],
)
def test_resolver_spellings(vcov, cluster, expected):
    assert resolve_vcov(vcov, estimator="x()", accepted=LINEAR, cluster=cluster) == expected


@pytest.mark.parametrize(
    "vcov, cluster, accepted, match",
    [
        ("HC9", None, LINEAR, "unknown vcov 'HC9'"),
        ("HC2", None, {"iid", "HC1"}, "not available"),
        ("cluster", None, LINEAR, "needs cluster="),
        ("HC1", "g", LINEAR, "cluster= was given together"),
        ("robust", None, {"iid"}, "not available"),
        (1, None, LINEAR, "must be a string"),
    ],
)
def test_resolver_errors(vcov, cluster, accepted, match):
    robust = None if accepted == {"iid"} else "HC1"
    with pytest.raises(ValueError, match=match):
        resolve_vcov(vcov, estimator="x()", accepted=accepted, cluster=cluster, robust=robust)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_ent, n_t = 30, 6
    n = n_ent * n_t
    x, z = rng.normal(size=n), rng.normal(size=n)
    d = pd.DataFrame({
        "entity": np.repeat(np.arange(n_ent), n_t),
        "time": np.tile(np.arange(n_t), n_ent),
        "x": x, "z": z, "w": z + x + rng.normal(size=n),
    })
    eta = 0.5 + 0.8 * x - 0.4 * z
    d["y"] = eta + rng.normal(size=n)
    d["yb"] = (eta + rng.logistic(size=n) > 0).astype(int)
    d["yc"] = rng.poisson(np.exp(0.3 * x))
    d["yo"] = np.digitize(eta + rng.logistic(size=n), [0.0, 1.0])
    d["yt"] = np.maximum(d["y"], 0.0)
    return d


def _pc(d: pd.DataFrame) -> oe.PanelContext:
    return oe.PanelContext(d, entity="entity", time="time")


@pytest.mark.parametrize(
    "call, default",
    [
        (lambda d: oe.ols("y ~ x + z", data=d), "HC1"),
        (lambda d: oe.ols("y ~ x + z", data=d, cluster="entity"), "cluster"),
        (lambda d: oe.fe("y ~ x + z", data=d, entity="entity"), "cluster"),
        (lambda d: oe.fe("y ~ x + z", data=d, fixed_effects=["entity"]), "HC1"),
        (lambda d: oe.logit("yb ~ x + z", data=d), "HC1"),
        (lambda d: oe.probit("yb ~ x + z", data=d), "HC1"),
        (lambda d: oe.mlogit("yo ~ x + z", data=d), "HC1"),
        (lambda d: oe.ologit("yo ~ x + z", data=d), "HC1"),
        (lambda d: oe.tobit("yt ~ x + z", data=d), "HC1"),
        (lambda d: oe.poisson("yc ~ x + z", data=d, entity="entity"), "cluster"),
        (lambda d: oe.nbreg("yc ~ x + z", data=d, fixed_effects=["entity"]), "HC1"),
        (lambda d: oe.iv("y ~ z | x ~ w", data=d), "robust"),
        (lambda d: oe.quantile_reg("y ~ x + z", data=d), "iid"),
        (lambda d: _pc(d).pooled("y ~ x + z"), "cluster"),
        (lambda d: _pc(d).re("y ~ x + z"), "iid"),
    ],
    ids=["ols", "ols_cluster", "fe_entity", "fe_absorbed", "logit", "probit", "mlogit",
         "ologit", "tobit", "poisson_entity", "nbreg", "iv", "quantile", "pooled", "re"],
)
def test_default_vcov_type(panel, call, default):
    r = call(panel)
    assert r.vcov_type == default
    assert r.call["vcov"] == default and "cov_type" not in r.call
    assert r.to_dict()["vcov_type"] == default


def test_fe_default_is_entity_cluster(panel):
    a = oe.fe("y ~ x + z", data=panel, entity="entity")
    b = oe.fe("y ~ x + z", data=panel, entity="entity", vcov="cluster", cluster="entity")
    npt.assert_allclose(a.std_errors, b.std_errors, rtol=0, atol=1e-14)


@pytest.mark.parametrize("model", ["logit", "probit"])
def test_binary_hc1_is_stata_robust(panel, model):
    # Stata vce(robust) = sandwich * N/(N-1) (the mlogit Stata fixture pins the
    # same convention to 1e-8); HC0 is the plain sandwich.
    hc0 = getattr(oe, model)("yb ~ x + z", data=panel, vcov="HC0")
    hc1 = getattr(oe, model)("yb ~ x + z", data=panel)
    n = len(panel)
    npt.assert_allclose(hc1.std_errors ** 2, hc0.std_errors ** 2 * n / (n - 1), rtol=1e-12)


def test_ols_one_element_cluster_list_clusters(panel):
    # 1.x silently fell back to HC2 for cluster=["entity"].
    a = oe.ols("y ~ x + z", data=panel, cluster=["entity"])
    b = oe.ols("y ~ x + z", data=panel, cluster="entity")
    assert a.vcov_type == "cluster"
    npt.assert_allclose(a.std_errors, b.std_errors, rtol=0, atol=1e-14)
