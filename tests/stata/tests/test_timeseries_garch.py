"""Stata parity tests for GARCH(1,1) (``oe.garch`` vs Stata ``arch``).

Fixture inputs
--------------
Both the Stata ``.do`` (``tests/stata/generate-fixtures/garch_basic.do``) and
this test read ``tests/r/fixtures/inputs/garch_input.csv`` (600 obs).
Stata ``arch y, arch(1) garch(1)`` freely estimates the variance constant
``omega`` via full MLE with Gaussian errors -- identical to ``arch`` /
``rugarch`` and to OE's ``garch(p=1, q=1)`` (no variance-targeting divergence,
confirmed per standing rule 1).

Tolerance
---------
**Documented exception to the rule-2 1e-6 ceiling.**  The remaining
coefficient-level gap (~1e-3 relative on beta) is the omega-beta ridge:
omega and beta are near-collinear in the variance recursion
``h_t = omega + alpha*e^2 + beta*h_{t-1}``, so the likelihood is flat along
the ridge.  This is a genuine flat-likelihood identifiability issue, not
optimizer noise (arch is deterministic to ~1e-7).  The presample backcast
convention was matched to Stata/R (``mean(e²)``), closing the LL gap from
~1.4e-4 relative to ~2.5e-9 relative.  The 6e-3 relative tolerance covers
the residual ridge-driven coefficient spread with margin.
"""

from __future__ import annotations

from pathlib import Path

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

RTOL = 6e-3

REPO_ROOT = Path(__file__).resolve().parents[3]
GARCH_INPUT = REPO_ROOT / "tests" / "r" / "fixtures" / "inputs" / "garch_input.csv"

S_GARCH = read_stata("garch_basic")


def test_garch11_parity():
    """GARCH(1,1) parameters + log-likelihood vs Stata ``arch garch(1)``."""
    y = pd.read_csv(GARCH_INPUT)["y"].astype(float).reset_index(drop=True)
    r = oe.garch(y, p=1, q=1)
    npt.assert_allclose(
        [r.params["mu"], r.params["omega"], r.params["alpha[1]"], r.params["beta[1]"], r.llf],
        [S_GARCH["mu"], S_GARCH["omega"], S_GARCH["alpha"], S_GARCH["beta"], S_GARCH["ll"]],
        rtol=RTOL,
    )
