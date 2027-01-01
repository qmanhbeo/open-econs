"""Stata parity tests for collinear designs: which regressor is omitted.

Two kinds of check:

1. **Live Stata runs, reduced model** (run now).  Stata keeps regressors in
   varlist order and omits a later one that is collinear with earlier ones
   (Stata manual [P] _rmcoll, example 1: ``_rmcoll turn trunk tt`` with
   ``tt = turn + trunk`` reports "tt omitted because of collinearity"), or one
   absorbed by the panel fixed effects ([XT] xtreg, example 2: "grade omitted
   because of collinearity").  After the omission Stata reports exactly the
   fit of the reduced model.  So adding a collinear column to the data behind
   an existing live-Stata fixture must give that fixture's numbers, with the
   added column listed in ``result.omitted``.
2. **Direct Stata runs** of ``tests/stata/generate-fixtures/collinear.do``
   (``regress`` and ``xtreg, fe`` on a collinear design).  These skip until
   ``collinear.dta`` is generated with Stata and committed.
"""

from __future__ import annotations

import warnings

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..stata_runner import EXPECTED_DIR, INPUTS_DIR, read_stata
from .test_stata_ols import S_BASIC, S_ROBUST
from .test_stata_panel import S_PANEL_FE

pytestmark = pytest.mark.stata

TOL = 1e-6

CASES = {
    # case: (estimator, formula, vcov, omitted by Stata)
    "reg123": ("ols", "y ~ x1 + x2 + x3", "iid", ("x3",)),
    "reg132": ("ols", "y ~ x1 + x3 + x2", "iid", ("x2",)),
    "regdup": ("ols", "y ~ x1 + x1d + x2", "iid", ("x1d",)),
    "regrob": ("ols", "y ~ x1 + x2 + x3", "HC1", ("x3",)),
    "xtz": ("fe", "y ~ x1 + x2 + z", "iid", ("z",)),
    "xt123": ("fe", "y ~ x1 + x2 + x3", None, ("x3",)),
}


@pytest.fixture(scope="module")
def stata() -> dict[str, float]:
    if not (EXPECTED_DIR / "collinear.dta").exists():
        pytest.skip("collinear.dta not generated yet (run collinear.do in Stata)")
    return read_stata("collinear")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_csv(INPUTS_DIR / "df_collinear.csv")


@pytest.mark.parametrize("case", list(CASES))
def test_collinear_matches_stata(stata, df, case):
    kind, formula, vcov, omitted = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", vm.CollinearityWarning)
        if kind == "ols":
            m = vm.ols(formula, data=df, vcov=vcov)
        else:
            m = vm.fe(formula, data=df, entity="firm", vcov=vcov)
    # Stata's omitted regressor carries se = 0; verimetrics names it.
    for v in omitted:
        assert stata[f"{case}_se_{v}"] == 0
    assert m.omitted == omitted
    assert m.nobs == stata[f"{case}_n"]
    for term in m.coefficients.index:
        key = "_cons" if term == "Intercept" else term
        npt.assert_allclose(m.coefficients[term], stata[f"{case}_b_{key}"],
                            rtol=0, atol=TOL)
        npt.assert_allclose(m.std_errors[term], stata[f"{case}_se_{key}"],
                            rtol=0, atol=TOL)


# -- 1. live Stata fixtures of the reduced model ----------------------------

OLS_KEYS = {"Intercept": "int", "x1": "x1", "x2": "x2"}


@pytest.mark.parametrize(
    ("formula", "vcov", "ref"),
    [
        ("y ~ x1 + x2 + x12", "iid", S_BASIC),
        ("y ~ x1 + x2 + x12", "HC1", S_ROBUST),
        ("y ~ x1 + x2 + x1d", "iid", S_BASIC),
    ],
    ids=["combination_iid", "combination_HC1", "duplicate_iid"],
)
def test_omitted_regressor_gives_stata_reduced_fit(df_ols, formula, vcov, ref):
    df = df_ols.copy()
    df["x12"] = df["x1"] + 2.0 * df["x2"]
    df["x1d"] = df["x1"]
    with pytest.warns(vm.CollinearityWarning):
        m = vm.ols(formula, data=df, vcov=vcov)
    assert m.omitted == (formula.split(" + ")[-1],)
    npt.assert_allclose(m.std_errors.values, [ref[f"se_{OLS_KEYS[t]}"] for t in m.std_errors.index],
                        rtol=1e-6)
    if ref is S_BASIC:
        npt.assert_allclose(m.coefficients.values,
                            [ref[f"b_{OLS_KEYS[t]}"] for t in m.coefficients.index], rtol=1e-6)
        assert m.nobs == int(ref["N"])


def test_absorbed_regressor_gives_stata_reduced_fit(df_panel):
    """``xtreg y x z w, fe`` with ``w`` constant within entity = ``xtreg y x z, fe``."""
    df = df_panel.copy()
    df["w"] = df["entity"].map(lambda e: (e * 7919) % 13 / 13.0)
    with pytest.warns(vm.CollinearityWarning):
        m = vm.fe("y ~ x + z + w", data=df, entity="entity", vcov="iid")
    assert m.omitted == ("w",)
    npt.assert_allclose(m.coefficients[["x", "z"]].values,
                        [S_PANEL_FE["b_x"], S_PANEL_FE["b_z"]], rtol=1e-6)
    npt.assert_allclose(m.std_errors[["x", "z"]].values,
                        [S_PANEL_FE["se_x"], S_PANEL_FE["se_z"]], rtol=1e-6)
    assert m.nobs == int(S_PANEL_FE["N"])
