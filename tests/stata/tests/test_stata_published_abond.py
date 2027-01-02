"""abond() against xtabond2 output printed in Roodman (2009), Stata Journal 9(1).

Arellano and Bond's firms: 140 of them over 1976-1984, unbalanced.  The live Stata
fixture is balanced and small, so this is the check of unbalanced panels, of several
instrumented variables and of uncollapsed system GMM.

The data are downloaded (the tests skip without a network).  Stata's abdata.dta stores
the logs in single precision, and so does the fixture below.  The standard errors
of the two models with option ``small`` are not compared with ``small=True``: xtabond2
then used N/(N-K+1), which the test applies.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm

pytestmark = [pytest.mark.stata, pytest.mark.filterwarnings("ignore::verimetrics.errors.CollinearityWarning")]

URL = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/plm/EmplUK.csv")
ATOL = 1e-6


@pytest.fixture(scope="module")
def firms() -> pd.DataFrame:
    try:
        with urllib.request.urlopen(URL, timeout=60) as resp:
            raw = pd.read_csv(io.BytesIO(resp.read()))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        pytest.skip(f"cannot download EmplUK.csv: {exc}")
    d = raw.sort_values(["firm", "year"], ignore_index=True)
    for name, column in (("n", "emp"), ("w", "wage"), ("k", "capital"), ("ys", "output")):
        d[name] = np.log(d[column]).astype("float32").astype(float)
        for lag in (1, 2):
            d[f"{name}L{lag}"] = d.groupby("firm")[name].shift(lag)
    return d


X = ["w", "wL1", "k", "kL1", "kL2", "ys", "ysL1", "ysL2"]
DIFF = {"formula": "n ~ " + " + ".join(X) + " + C(year)", "lags": 2}
NAMES = ["L1.n", "L2.n", *X]
MODELS = {
    "strictly_exogenous": {
        "fit": {**DIFF, "exogenous": [*X, "C(year)"]}, "names": NAMES, "small": False,
        "b": [.6862261, -.0853582, -.6078208, .3926237, .3568456, -.0580012, -.0199475,
              .6085073, -.7111651, .1057969],
        "se": [.1445943, .0560155, .1782055, .1679931, .0590203, .0731797, .0327126,
               .1725313, .2317163, .1412021],
        "tests": [-3.60, -0.52, 31.38, 0.177], "sargan": 67.59, "counts": [611, 140, 41, 25]},
    "wage_and_capital_instrumented": {
        "fit": {**DIFF, "exogenous": ["ys", "ysL1", "ysL2", "C(year)"],
                "gmm_lags": {"wL1": None, "kL1": None, "kL2": None}},
        "names": NAMES, "small": True,
        "b": [.8179867, -.1122756, -.6816685, .6557083, .3525689, -.1536626, -.0304529,
              .6509498, -.9162028, .2786584],
        "se": [.0859761, .0502366, .1425813, .202368, .1217997, .0862928, .0321355,
               .189582, .2639274, .1855286],
        "tests": [-5.39, -0.78, 73.72, 0.487], "sargan": 120.62, "counts": [611, 140, 90, 74]},
    "system": {
        "fit": {"formula": "n ~ w + wL1 + k + kL1 + C(year)", "system": True,
                "exogenous": {"C(year)": "level"}, "gmm_lags": {"wL1": None, "kL1": None}},
        "names": ["L1.n", "w", "wL1", "k", "kL1", *[f"C(year)[T.{y}]" for y in range(1977, 1984)],
                  "_cons"],
        "small": True,
        "b": [.9356053, -.6309761, .4826203, .4839299, -.4243928, -.0240573, -.0176523,
              -.0026515, -.0173995, -.0435283, -.0096193, .0038132, .5522011],
        "se": [.026569, .1192834, .1383132, .0544281, .059088, .0296969, .0229277,
               .0207492, .0221715, .0193348, .0186829, .0171959, .1971607],
        "tests": [-5.46, -0.25, 110.70, 0.218], "sargan": 186.90, "counts": [891, 140, 113, 100]},
}


@pytest.mark.parametrize("name", MODELS)
def test_one_step(firms, name):
    m = MODELS[name]
    common = {"data": firms, "entity": "firm", "time": "year", "step": "one-step",
              "collapse": False, "small": False}
    r = vm.abond(**m["fit"], **common)
    assert [r.n_obs, r.n_entities, r.n_instruments, r.hansen_j_dof] == m["counts"]
    N, G, K = r.n_obs, r.n_entities, len(r.coefficients)
    factor = np.sqrt(N / (N - K + 1) * G / (G - 1)) if m["small"] else 1.0
    np.testing.assert_allclose(r.coefficients[m["names"]], m["b"], rtol=0, atol=ATOL)
    np.testing.assert_allclose(r.std_errors[m["names"]] * factor, m["se"], rtol=0, atol=ATOL)
    z1, z2, hansen, p = m["tests"]
    np.testing.assert_allclose([r.ar1_stat, r.ar2_stat, r.hansen_j], [z1, z2, hansen], atol=0.0051)
    assert r.hansen_j_pvalue == pytest.approx(p, abs=0.00051)

    sargan = vm.abond(**m["fit"], **common, vcov="iid").hansen_j
    if name == "system":
        # xtabond2 before 2.8.3 divided sig2 by the observations in levels (891)
        # instead of those in differences (751); fixed since, see its change log.
        sargan *= 891 / 751
    assert sargan == pytest.approx(m["sargan"], abs=0.0051)


def test_two_step_coefficient(firms):
    """Printed in the text: 0.629 (column a2 of Arellano and Bond's Table 4)."""
    m = MODELS["strictly_exogenous"]["fit"]
    r = vm.abond(**m, data=firms, entity="firm", time="year", collapse=False)
    assert round(r.coefficients["L1.n"], 3) == 0.629
