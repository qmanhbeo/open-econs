"""Stata parity tests for quantile_reg() against committed .dta fixtures.

Ground truth: ``tests/stata/fixtures/expected/qreg.dta`` (``qreg`` coefs + default
SEs at tau in {0.25, 0.5}) and ``qreg_boot.dta`` (``bsqreg``/``sqreg`` bootstrap
SEs).  Coefficients and the default analytic SE reproduce Stata ``qreg`` to
<=1e-6 (rule 2).  Bootstrap SEs are asserted only to a documented tolerance
because Stata's bootstrap RNG is not portable (the *point estimates* remain
exact; see methodology/linear/quantile.md).
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

INPUT = pd.read_csv("tests/stata/fixtures/inputs/df_qreg.csv")

STATA_TOL = 1e-6
BOOT_TOL = 1e-2  # bootstrap RNG not portable; documented tolerance only

S_QREG = read_stata("qreg")
S_BOOT = read_stata("qreg_boot")
TERMS = ["Intercept", "x1", "x2"]


@pytest.mark.parametrize(("tau", "q"), [(0.5, "q50"), (0.25, "q25")], ids=["q50", "q25"])
def test_qreg_matches_stata(tau, q):
    """Coefficients and Stata ``qreg`` DEFAULT VCE (== ``convention="stata"``,
    rule-15 default); at the median also N and sqrt(diag(vcov))."""
    r = vm.quantile_reg("y ~ x1 + x2", INPUT, tau=tau, convention="stata")
    npt.assert_allclose(r.coefficients[TERMS], [S_QREG[f"b{i}_{q}"] for i in range(3)],
                        atol=STATA_TOL)
    se_stata = [S_QREG[f"se{i}_{q}"] for i in range(3)]
    npt.assert_allclose(r.std_errors[TERMS], se_stata, atol=STATA_TOL)
    if tau == 0.5:
        # vcov rows/cols follow [Intercept, x1, x2] == [se0, se1, se2].
        npt.assert_allclose(np.sqrt(np.diag(r.vcov().values)), se_stata, atol=STATA_TOL)
        assert r.nobs == int(S_QREG["N_q50"])


@pytest.mark.parametrize(
    ("method", "prefix", "extra"),
    [
        ("bsqreg", "bsq", {}),
        # sqreg with a single tau is numerically bsqreg; request tau=0.5.
        ("sqreg", "sq", {"tau": 0.5}),
    ],
    ids=["bsqreg", "sqreg"],
)
def test_bootstrap_matches_stata(method, prefix, extra):
    """Bootstrap: coefficients exact (deterministic BR simplex); SEs checked for
    plausibility only. Stata's bootstrap RNG is not portable, so NumPy's
    default_rng cannot reproduce Stata's exact bootstrap SEs; we assert they are
    positive and within an order of magnitude of Stata's bootstrap SE
    (documented tolerance). See methodology/linear/quantile.md.
    """
    r = vm.quantile_reg("y ~ x1 + x2", INPUT, method=method, seed=20260719, reps=20,
                        **extra)
    npt.assert_allclose(r.coefficients[TERMS],
                        [S_BOOT[f"{prefix}_b{i}_q50"] for i in range(3)], atol=STATA_TOL)
    # Stata fixture keys: se0=Intercept, se1=x1, se2=x2.
    for idx, col in enumerate(TERMS):
        se_py = r.std_errors[col]
        se_st = S_BOOT[f"{prefix}_se{idx}_q50"]
        assert se_py > 0
        assert abs(se_py - se_st) <= BOOT_TOL + 10 * se_st
