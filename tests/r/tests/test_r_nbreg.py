"""R parity tests for ``vm.nbreg`` (NB2, pooled + fixed effects).

Source-verified against R ``fixest::fenegbin`` (FE NB2) and R ``MASS::glm.nb``
(pooled NB2).  ``vm.nbreg(dispersion="const")`` reproduces the textbook NB2
gamma-Poisson mixture to ``1e-6`` on coefficients, ``theta = 1/alpha``, and
log-likelihood.  See ``methodology/limited/nbreg.md``.

Fixtures:
    tests/r/fixtures/expected/nbreg.json  (tests/r/generate-fixtures/nbreg.R)
    tests/r/fixtures/inputs/nbreg_input.csv

All assertions at ``atol=1e-6`` — nothing loosened (rule 2).
"""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

from verimetrics.models.limited.nbreg import nbreg

from ..r_runner import read_r

pytestmark = pytest.mark.r

R = read_r("nbreg")
DF = pd.read_csv("tests/r/fixtures/inputs/nbreg_input.csv")


def test_pooled_matches_glm_nb():
    """Pooled NB2 (glm.nb): coefs, theta = 1/alpha, loglik and OIM SEs."""
    r = nbreg("y ~ x1 + x2", data=DF, dispersion="const", vcov="iid", convention="r")
    npt.assert_allclose(
        [r.coefficients["x1"], r.coefficients["x2"], r.theta(), 1.0 / r.alpha(),
         r.llf, r.std_errors["x1"], r.std_errors["x2"]],
        [R["b_x1_p"], R["b_x2_p"], R["theta_p"], R["theta_p"],
         R["loglik_p"], R["se_x1_p"], R["se_x2_p"]],
        rtol=0, atol=1e-6,
    )


def test_fe_matches_fenegbin():
    """FE NB2 (fenegbin): coefs, theta and loglik."""
    r = nbreg("y ~ x1 + x2", data=DF, fixed_effects=["firm", "year"])
    npt.assert_allclose(
        [r.coefficients["x1"], r.coefficients["x2"], r.theta(), r.llf],
        [R["b_x1"], R["b_x2"], R["theta"], R["loglik"]],
        rtol=0, atol=1e-6,
    )
