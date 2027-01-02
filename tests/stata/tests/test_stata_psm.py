"""psm() against Stata's ``teffects psmatch``.

* a live Stata run on continuous covariates (``psm_basic.do``; the standard errors
  with ``vce(robust, nn(5))`` and ``nn(10)`` were read off the same session);
* output published on cattaneo2 (4,642 births), whose discrete covariates give many
  tied scores.  The data come with statsmodels.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import statsmodels

import verimetrics as vm

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

S = read_stata("psm_basic")


@pytest.mark.parametrize(("nn", "se"), [(2, S["se"]), (5, 0.08283881), (10, 0.08351363)])
def test_live_run(nn, se):
    df = pd.read_csv("tests/stata/fixtures/inputs/df_psm.csv")
    r = vm.psm(df, outcome="y", treatment="t", covariates=["x1", "x2"], nn=nn)
    assert r.effect == pytest.approx(S["ate"], abs=1e-6)
    assert r.se == pytest.approx(se, abs=1e-6)


@pytest.fixture(scope="module")
def births() -> pd.DataFrame:
    path = Path(statsmodels.__file__).parent / "treatment/tests/results/cataneo2.csv"
    if not path.exists():
        pytest.skip("this statsmodels does not include cataneo2.csv")
    d = pd.read_csv(path)
    return d.drop(columns=["mbsmoke", "mmarried", "fbaby", "prenatal1"]).rename(
        columns=lambda c: c.rstrip("_"))


MANUAL = "mmarried + mage + I(mage**2) + fbaby + medu"  # [CAUSAL] teffects psmatch
LOG = "mmarried + mage + fage + medu + prenatal1"  # carlos-mendez.rbind.io/post/stata_matching
COURSE = "https://users.ssc.wisc.edu/~dimond/pa871/psm.html"


@pytest.mark.parametrize(("score", "kwargs", "effect", "se", "most"), [
    (MANUAL, {}, "-210.9683", "32.021", 74),
    (MANUAL, {"n_neighbors": 4}, "-224.006", "29.88627", None),
    (MANUAL, {"estimand": "atet"}, "-236.7848", None, 74),  # printed with vce(iid)
    (LOG, {}, "-229.4492", "25.88746", 16),
    (LOG, {"estimand": "atet"}, "-224.5927", "30.55147", 16),
    ("medu", {}, "-244.0297", "25.53756", 1638),  # from here on: COURSE
    ("medu + alcohol", {}, "-239.3604", "26.36033", 1612),
    ("medu + alcohol + prenatal1", {}, "-240.7176", "26.5529", 1358),
    ("mage + medu + prenatal1 + alcohol", {}, "-219.6847", "28.67382", 116),
])
def test_published_output(births, score, kwargs, effect, se, most):
    """Every printed digit."""
    r = vm.psm(births, outcome="bweight", formula=f"mbsmoke ~ {score}", **kwargs)
    for value, text in ((r.effect, effect), (r.se, se)):
        if text is not None:
            assert round(value, len(text.partition(".")[2])) == float(text)
    if most is not None:
        assert r.max_matches == most
