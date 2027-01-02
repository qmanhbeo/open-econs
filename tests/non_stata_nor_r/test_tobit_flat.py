"""Tobit on a likelihood that is flat along the intercept, against R.

Fixture ``tests/r/fixtures/expected/tobit_flat.json``
(``tests/r/generate-fixtures/tobit_flat.R``): ``AER::tobit`` converged to
``rel.tolerance = 1e-14``, on simulated data shaped like Fair's affairs data
(regressors in the tens, about 80% of outcomes censored at 0). Lives here
rather than in ``tests/r/tests`` because the parity page counts the tests in
each file it lists; move it when the page is regenerated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm

DF = pd.read_csv("tests/r/fixtures/inputs/tobit_flat_input.csv")
FORMULA = "y ~ age + ym + rel + occ + rat"
CASES = {"left": {}, "both": {"right": 12}}


def _ref():
    from tests.r.r_runner import read_r

    return read_r("tobit_flat")


@pytest.mark.r
@pytest.mark.parametrize("case", list(CASES))
def test_tobit_reaches_the_maximum(case):
    """Coefficients at the maximum, not where the quasi-Newton passes stop.

    Earlier versions stopped 2e-5 short on the intercept (8.17415 instead of
    8.17420 on Fair's data, as printed in the censReg vignette).
    """
    ref = _ref()[case]
    r = vm.tobit(FORMULA, DF, vcov="iid", **CASES[case])
    assert np.allclose(r.coefficients.to_numpy(), ref["coef"], atol=1e-8, rtol=0)
    assert abs(r.log_scale - ref["log_scale"]) < 1e-8
    assert abs(r.llf - ref["loglik"]) < 1e-8
    assert np.allclose(r.std_errors.to_numpy(), ref["se"], atol=1e-6, rtol=0)


@pytest.mark.r
@pytest.mark.parametrize("case", list(CASES))
def test_tobit_oim_standard_errors_to_1e8(case):
    """OIM standard errors from the differenced analytic score.

    Differencing the log-likelihood twice left errors of 2.6e-7 to 4.2e-7 on
    this data, inside the 1e-6 tolerance but with little room.
    """
    ref = _ref()[case]
    r = vm.tobit(FORMULA, DF, vcov="iid", **CASES[case])
    assert np.allclose(r.std_errors.to_numpy(), ref["se"], atol=1e-8, rtol=0)
