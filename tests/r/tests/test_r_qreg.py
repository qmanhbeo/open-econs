"""R parity tests for quantile_reg() against committed .json fixtures.

Ground truth: ``tests/r/fixtures/expected/qreg.json`` produced by R's
``quantreg::rq(method="br")`` + ``summary.rq(se="ker", hs=TRUE)``.  Coefficients
reproduce R to machine precision; ``convention="r"`` reproduces R's Powell
kernel sandwich VCE to <=1e-6 (rule 2).  ``convention="stata"`` intentionally
follows Stata's sparsity VCE and is covered by the Stata fixture instead.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from ..r_runner import read_r

pytestmark = pytest.mark.r

INPUT = pd.read_csv("tests/r/fixtures/inputs/qreg_input.csv")

R_TOL = 1e-6


@pytest.mark.parametrize("tau, key", [(0.5, "q50"), (0.25, "q25")])
def test_qreg_ker_matches_r(tau, key):
    """Coefficients and R ``summary.rq(se="ker", hs=TRUE)`` == ``convention="r"``."""
    ref = read_r("qreg")[key]
    res = vm.quantile_reg("y ~ x1 + x2", INPUT, tau=tau, convention="r")
    npt.assert_allclose(res.coefficients.values, ref["coef"], atol=R_TOL)
    npt.assert_allclose(res.std_errors.values, ref["se"], atol=R_TOL)
    npt.assert_allclose(np.sqrt(np.diag(res.vcov().values)), ref["se"], atol=R_TOL)
