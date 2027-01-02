"""R parity for rdd()'s built-in local linear estimator.

The built-in path runs when ``rdrobust`` is not installed (as on CI) or when
``bandwidth_select="ik"``.  Ground truth: ``tests/r/fixtures/expected/
rdd_builtin.json``, a base-R transcription of R rdrobust's conventional
estimate and standard error at a given bandwidth (see the header of
``tests/r/generate-fixtures/rdd_builtin.R``), which agrees with the authors'
Python rdrobust to machine precision.  The input puts the running variable on a
0.01 grid, so it has many tied values and, at h = 0.5, points exactly on the
bandwidth edge.
"""

from __future__ import annotations

import pandas as pd
import pytest

import verimetrics as vm
from ..r_runner import read_r

pytestmark = pytest.mark.r

INPUT = pd.read_csv("tests/r/fixtures/inputs/rdd_builtin_input.csv")
R_TOL = 1e-6


def _fit(key: str) -> tuple[vm.models.causal.rdd.RDResult, dict]:
    ref = read_r("rdd_builtin")[key]
    fuzzy = key.startswith("fuzzy")
    vcov = "nn" if "_nn_" in key else "HC0"
    res = vm.rdd(INPUT, outcome="y", running="x", cutoff=0.0,
                 treatment="t" if fuzzy else None, fuzzy=fuzzy,
                 bandwidth=ref["h"], bandwidth_select="ik", vcov=vcov)
    return res, ref


@pytest.mark.parametrize("key", ["sharp_nn_h0.237", "sharp_hc0_h0.237"])
def test_rdd_builtin_tied_running_variable(key):
    """Tied running values enter the nearest-neighbour match as one block."""
    res, ref = _fit(key)
    assert abs(res.effect - ref["effect"]) < R_TOL
    assert abs(res.se - ref["se"]) < R_TOL
    assert (res.n_left, res.n_right) == (ref["n_left"], ref["n_right"])


@pytest.mark.parametrize("key", ["sharp_nn_h0.5", "sharp_hc0_h0.5"])
def test_rdd_builtin_drops_points_on_the_bandwidth_edge(key):
    """Points at exactly |x - c| = h have zero kernel weight and leave the sample.

    They change nothing in the fit, but they were counted in n_left/n_right and
    served as nearest neighbours, which moved the NN standard error.
    """
    res, ref = _fit(key)
    assert abs(res.effect - ref["effect"]) < R_TOL
    assert abs(res.se - ref["se"]) < R_TOL
    assert (res.n_left, res.n_right) == (ref["n_left"], ref["n_right"])


@pytest.mark.parametrize(
    "key", ["fuzzy_nn_h0.237", "fuzzy_hc0_h0.237", "fuzzy_nn_h0.5", "fuzzy_hc0_h0.5"])
def test_rdd_builtin_fuzzy_se_includes_covariance(key):
    """Fuzzy SE: delta method with the covariance of reduced form and first stage."""
    res, ref = _fit(key)
    assert abs(res.effect - ref["effect"]) < R_TOL
    assert abs(res.se - ref["se"]) < R_TOL
    assert (res.n_left, res.n_right) == (ref["n_left"], ref["n_right"])
