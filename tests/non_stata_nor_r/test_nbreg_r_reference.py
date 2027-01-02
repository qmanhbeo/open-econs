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


WDF = pd.read_csv("tests/r/fixtures/inputs/nbreg_weights_input.csv")


@pytest.mark.parametrize("vcov, key", [("iid", "se"), ("HC0", "se_hc0")])
def test_weighted_nb2_standard_errors_use_the_weights(vcov, key):
    """glm.nb(weights=): the information and the scores carry the weights.

    Earlier versions fitted with the weights but computed the variance as if
    every weight were 1.
    """
    ref = read_r("nbreg_weights")
    r = vm.nbreg("y ~ x1 + x2 + x4", data=WDF, weights="w", dispersion="const",
                 vcov=vcov, convention="r")
    terms = ["Intercept" if t == "(Intercept)" else t for t in ref["terms"]]
    npt.assert_allclose(r.coefficients[terms].to_numpy(), ref["coef"], rtol=0, atol=R_TOL)
    npt.assert_allclose(r.std_errors[terms].to_numpy(), ref[key], rtol=0, atol=R_TOL)
    assert abs(r.theta() - ref["theta"]) < R_TOL
    assert abs(r.llf - ref["loglik"]) < R_TOL


def test_weighted_nb2_stata_oim_is_the_weighted_hessian():
    """convention="stata": the beta block of the inverse observed information of
    the weighted log-likelihood in (beta, ln alpha), here by finite differences."""
    import numpy as np
    from scipy.special import gammaln

    r = vm.nbreg("y ~ x1 + x2 + x4", data=WDF, weights="w", dispersion="const",
                 vcov="iid", convention="stata")
    X = np.column_stack([np.ones(len(WDF)), WDF[["x1", "x2", "x4"]].to_numpy()])
    y, w = WDF["y"].to_numpy(float), WDF["w"].to_numpy(float)

    def loglik(p):
        mu, a = np.exp(X @ p[:4]), np.exp(-p[4])  # a = 1/alpha
        return np.sum(w * (a * np.log(a / (a + mu)) + y * np.log(mu / (a + mu))
                           + gammaln(y + a) - gammaln(a) - gammaln(y + 1)))

    p0 = np.r_[r.coefficients.to_numpy(), np.log(r.alpha())]
    h, k = 1e-4, len(p0)
    H = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (loglik(p0 + ei + ej) - loglik(p0 + ei - ej)
                       - loglik(p0 - ei + ej) + loglik(p0 - ei - ej)) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(-H))[:4])
    npt.assert_allclose(r.std_errors.to_numpy(), se, rtol=0, atol=1e-6)
