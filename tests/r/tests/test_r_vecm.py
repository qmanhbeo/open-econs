"""Structural tests for VECM estimation (``vecm_fit``) and ``vec2var``.

The R fixture (``var_basic.json``) does not store VECM estimation results
(alpha, beta, gamma), so there is no numerical VECM parity here; the
Johansen trace/max-eigenvalue statistics for the same deterministic
specifications are pinned against R ``ca.jo`` in ``test_r_johansen.py``.

These tests check the structural properties of the Case 3 (``"co"``,
unrestricted constant, coint_rank=1) VECM and of its VAR-in-levels
representation from ``vec2var()`` (R ``vars::vec2var(z, r)``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import verimetrics as oe

pytestmark = pytest.mark.r

DF_VAR_INPUT = pd.read_csv("tests/r/fixtures/inputs/var_input.csv")


def test_vecm_and_vec2var_structure():
    vecm = oe.vecm_fit(DF_VAR_INPUT, k_ar_diff=1, coint_rank=1, deterministic="co")
    assert (vecm.neqs, vecm.k_ar, vecm.coint_rank) == (2, 2, 1)
    assert vecm.alpha.shape == (2, 1)
    assert vecm.beta.shape == (2, 1)
    assert np.all(np.linalg.eigvalsh(vecm.sigma_u) > 0)
    assert np.isfinite(vecm.llf) and vecm.llf < 0
    assert vecm.nobs > 0

    var = oe.vec2var(vecm)
    assert (var.k_ar, var.neqs) == (2, 2)
    assert var.coefs.shape == (2, 2, 2)
    # 'co' -> intercept: params has neqs*k_ar + neqs rows (2*2 + 2 = 6)
    assert var.params.shape[0] == 6
    assert np.all(np.linalg.eigvalsh(var.sigma_u) > 0)
