"""Pooled NB2 against R ``MASS::glm.nb`` on a realistically sized sample.

Reads an R fixture like ``tests/r/tests/test_r_nbreg.py`` but lives here
because the parity page (``.github/scripts/build_parity_page.py``) counts the
tests in every file it lists; move it into ``test_r_nbreg.py`` when the page is
regenerated.

Fixture: ``tests/r/fixtures/expected/nbreg_pooled.json``
(``tests/r/generate-fixtures/nbreg_pooled.R``), 4,400 rows and seven regressors.
At this size the joint BFGS fit stops with "precision loss" at the optimum, and
earlier versions replaced its point with an unconverged Nelder-Mead run: the
log-likelihood came out near -12122 instead of -11745.
"""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from tests.r.r_runner import read_r

pytestmark = pytest.mark.r

DF = pd.read_csv("tests/r/fixtures/inputs/nbreg_pooled_input.csv")
R_TOL = 1e-6


def test_pooled_nb2_reaches_the_mle_on_a_large_sample():
    ref = read_r("nbreg_pooled")
    r = vm.nbreg("y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7", data=DF,
                 dispersion="const", vcov="iid", convention="r")
    terms = ["Intercept" if t == "(Intercept)" else t for t in ref["terms"]]
    npt.assert_allclose(r.coefficients[terms].to_numpy(), ref["coef"], rtol=0, atol=R_TOL)
    npt.assert_allclose(r.std_errors[terms].to_numpy(), ref["se"], rtol=0, atol=R_TOL)
    assert abs(r.theta() - ref["theta"]) < R_TOL
    assert abs(r.llf - ref["loglik"]) < R_TOL
