"""Stata parity tests for collinear designs: which regressor is omitted.

Anchor: Stata ``regress`` and ``xtreg, fe`` (``tests/stata/generate-fixtures/
collinear.do``) on a design with an exact linear combination
(``x3 = x1 + x2``), a duplicated regressor (``x1d = x1``) and a firm-level
constant (``z``) absorbed by firm fixed effects.  Stata keeps regressors in
varlist order and omits the later one, reporting it with b = se = 0;
verimetrics omits the same one and matches the kept coefficients.

The fixture needs a Stata run; until its ``.dta`` is committed these tests
skip.
"""

from __future__ import annotations

import warnings

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..stata_runner import EXPECTED_DIR, INPUTS_DIR, read_stata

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
