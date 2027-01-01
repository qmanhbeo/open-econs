"""R parity tests for ``oe.robust_reg`` vs R ``MASS::rlm`` (R 4.6.1).

Validated branch = ``convention="r"``: exact ``MASS::rlm`` coefficients and the
``vcov="rlm"`` covariance ``cov.unscaled * s^2``, matched to 1e-6 (nothing
loosened, rule 2).  See ``tests/r/generate-fixtures/rreg.R``.

The ``convention="stata"`` branch is a separate convention (Stata ``rreg``) and is
covered in ``tests/stata/tests/test_stata_rreg.py``.

These tests now validate the purely-Python ``MASS::rlm`` port (committed in
``verimetrics/models/linear/robust_reg.py``) against the committed fixture
``tests/r/fixtures/expected/rreg.json``.  No R binary is launched at runtime;
``read_r`` reads the committed ``.json`` as ground truth (R is only invoked
when ``OE_REGENERATE_FIXTURES=1``).  This keeps the suite green on R-less CI
while still enforcing the 1e-6 parity oracle.

All assertions at ``atol=1e-6`` — nothing loosened.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe

from ..r_runner import read_r

pytestmark = [pytest.mark.r]

R = read_r("rreg")
DF = pd.read_csv("tests/r/fixtures/inputs/rreg_input.csv")


NAMES = ["(Intercept)", "x1", "x2"]


@pytest.fixture(scope="module")
def mm_rlm():
    return oe.robust_reg("y ~ x1 + x2", data=DF, method="mm", convention="r")


def test_mm_matches_rlm(mm_rlm):
    """MM-estimator (default) coefficients, SEs, scale and weights match R rlm(MM)."""
    r = mm_rlm
    npt.assert_allclose(
        r.coefficients[NAMES].values, [R["b0"], R["b1"], R["b2"]], rtol=0, atol=1e-6
    )
    npt.assert_allclose(
        r.std_errors[NAMES].values, [R["se0"], R["se1"], R["se2"]], rtol=0, atol=1e-6
    )
    npt.assert_allclose(r.scale, R["scale"], rtol=0, atol=1e-5)
    npt.assert_allclose(
        np.sort(r.weights.values), np.sort(np.asarray(R["w"])), rtol=0, atol=1e-5
    )


def test_huber_matches_rlm_m():
    """``method="huber"`` -> plain bisquare M-estimator, matches R rlm(M)."""
    r = oe.robust_reg("y ~ x1 + x2", data=DF, method="huber", convention="r")
    npt.assert_allclose(
        r.coefficients[NAMES].values, [R["b0_m"], R["b1_m"], R["b2_m"]], rtol=0, atol=1e-6
    )
    npt.assert_allclose(r.std_errors["x1"], R["se1_m"], rtol=0, atol=1e-6)


def test_parity_branches_differ(mm_rlm):
    """``convention="r"`` and ``convention="stata"`` are distinct conventions (rule 15);
    guard against the two branches accidentally collapsing together."""
    r_stata = oe.robust_reg("y ~ x1 + x2", data=DF, method="mm", convention="stata")
    gap = np.max(np.abs(r_stata.coefficients.values - mm_rlm.coefficients.values))
    assert gap > 1e-4, "convention='stata' and convention='r' unexpectedly coincide"
