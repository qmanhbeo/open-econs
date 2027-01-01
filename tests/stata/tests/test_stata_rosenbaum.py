"""Stata parity test for Rosenbaum bounds sensitivity analysis.

Validates ``rosenbaum_bounds()`` against Stata's ``rbounds`` (Gangl, v1.1.6)
on a small controlled pair-difference dataset that deliberately includes two
zero-difference pairs (exercising the zero-handling convention).

The fixture follows Stata's zero-difference convention:
  - Zero-diff pairs are included in the rank computation (they occupy the
    lowest rank positions).
  - Zero-diff pairs contribute 0 to T, E[T], and V[T] via psp=0, psm=0.

Reference
---------
Stata: ``rbounds`` (Markus Gangl, v1.1.6, SSC).
Python: ``rosenbaum_bounds()`` in ``verimetrics.models.causal.sensitivity``.
"""

from __future__ import annotations

import numpy.testing as npt
import pytest

from verimetrics.models.causal.sensitivity import rosenbaum_bounds
from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

S = read_stata("rosenbaum_pairs")

# Pair differences from the Stata fixture
_DIFFS = [1.5, 2.0, -0.5, 0.0, 3.0, -1.0, 0.5, -2.0, 0.0, 1.0]


def test_rosenbaum_pairs_parity():
    """N pairs and one-sided upper/lower p-values vs Stata rbounds at Γ = 1, 2, 3."""
    result = rosenbaum_bounds(_DIFFS, gamma_max=3.0, gamma_inc=1.0)
    assert result._n_pairs == int(S["N"])

    tidy = result.tidy()
    actual, expected = [], []
    for g in (1, 2, 3):
        row = tidy.query(f"abs(gamma - {g}.0) < 1e-12")
        actual += [row["upper_bound_p"].values[0], row["lower_bound_p"].values[0]]
        expected += [S[f"g{g}_sigp"], S[f"g{g}_sigm"]]
    npt.assert_allclose(actual, expected, rtol=1e-6)
