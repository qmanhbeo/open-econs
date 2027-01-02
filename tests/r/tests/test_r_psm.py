"""psm() against R's ``Matching::Match``: ATT and ATE, with and without ties."""

from __future__ import annotations

import pandas as pd
import pytest

import verimetrics as vm

from ..r_runner import read_r

pytestmark = pytest.mark.r

R = read_r("psm")
DF = pd.read_csv("tests/stata/fixtures/inputs/df_psm.csv").assign(
    g=lambda d: d["x1"].round(), k=lambda d: (d["x2"] > 0).astype(int))


@pytest.mark.parametrize("m", [1, 3])
@pytest.mark.parametrize("estimand", ["att", "ate"])
@pytest.mark.parametrize(("model", "covariates"), [("continuous", ["x1", "x2"]), ("tied", ["g", "k"])])
def test_effect_matches_r(model, covariates, estimand, m):
    r = vm.psm(DF, outcome="y", treatment="t", covariates=covariates, estimand=estimand, n_neighbors=m)
    assert r.effect == pytest.approx(R[model][f"{estimand}_{m}"], abs=1e-9)
