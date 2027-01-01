"""Stata parity tests for Oaxaca-Blinder (SSC: oaxaca v4.1.1, Ben Jann).

Each test class exercises one decomposition variant and compares every
component against Stata's ``e(b)`` matrix (column positions verified
from ``oaxaca.ado`` lines 1680-1693).

Terminology mapping (Stata ↔ OE):
  Two-fold:  gap ↔ total_gap, explained ↔ explained, unexplained ↔ unexplained
  Three-fold: gap ↔ total_gap, endowment ↔ explained, coefficients ↔ unexplained,
              interaction ↔ interaction
"""

from __future__ import annotations

import numpy as np
import pytest

import verimetrics as oe

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

# Module-level Stata caches.
S_TWO_FOLD = read_stata("oaxaca_two_fold")
S_THREE_FOLD = read_stata("oaxaca_three_fold")

# Gap, explained/endowment and unexplained/coefficients are large (~2-10), so
# 1e-6 rtol is feasible. Interaction can be near-zero (<<1 in typical data), so
# it additionally gets an absolute 1e-6 floor.
_RTOL = 1e-6
_ATOL_INTERACTION = 1e-6


def _check_component(oe_val: float, stata_name: str, stata: dict,
                     rtol: float = 1e-6, atol: float = 0.0) -> None:
    """Assert that *oe_val* matches *stata[stata_name]* within tolerance."""
    ref = stata[stata_name]
    ok = np.isclose(oe_val, ref, rtol=rtol, atol=atol)
    if not ok:
        rel_err = abs(oe_val - ref) / max(abs(ref), 1e-15)
        abs_err = abs(oe_val - ref)
        pytest.fail(
            f"{stata_name}: OE={oe_val:.10f}  Stata={ref:.10f}  "
            f"rel_err={rel_err:.2e}  abs_err={abs_err:.2e}"
        )


@pytest.mark.parametrize(
    ("reference", "prefix"),
    [
        ("pooled", "pooled"),   # pooled reference (including group dummy)
        ("omega", "omega"),     # Neumark omega, no group dummy
        ("group1", "weight1"),  # group 1 coefficients (Stata ``weight(1)``)
        ("group2", "weight0"),  # group 2 coefficients (Stata ``weight(0)``)
    ],
)
def test_two_fold(df_oaxaca, reference, prefix):
    r = oe.oaxaca("y ~ edu + age + female", data=df_oaxaca, by="female",
                  decomposition_type="two-fold", reference=reference)
    _check_component(r.total_gap, f"{prefix}_gap", S_TWO_FOLD, rtol=_RTOL)
    _check_component(r.explained, f"{prefix}_explained", S_TWO_FOLD, rtol=_RTOL)
    _check_component(r.unexplained, f"{prefix}_unexplained", S_TWO_FOLD, rtol=_RTOL)


@pytest.mark.parametrize(
    ("reverse", "prefix"),
    [
        (False, "threefold"),      # default: group 2 coefficients as reference
        (True, "threefold_rev"),   # Stata ``threefold(reverse)``: group 1 reference
    ],
    ids=["default", "reverse"],
)
def test_three_fold(df_oaxaca, reverse, prefix):
    """Three-fold 'endowment' ↔ ``.explained``, 'coefficients' ↔ ``.unexplained``."""
    kwargs = {"reverse": True} if reverse else {}
    r = oe.oaxaca("y ~ edu + age + female", data=df_oaxaca, by="female",
                  decomposition_type="three-fold", **kwargs)
    _check_component(r.total_gap, f"{prefix}_gap", S_THREE_FOLD, rtol=_RTOL)
    _check_component(r.explained, f"{prefix}_endowment", S_THREE_FOLD, rtol=_RTOL)
    _check_component(r.unexplained, f"{prefix}_coefficients", S_THREE_FOLD, rtol=_RTOL)
    _check_component(r.interaction, f"{prefix}_interaction", S_THREE_FOLD,
                     rtol=_RTOL, atol=_ATOL_INTERACTION)
