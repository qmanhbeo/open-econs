"""R parity for rdd()'s built-in local linear estimator and IK bandwidth.

These read R fixtures (``tests/r/fixtures``) like the files in
``tests/r/tests/``, but live here because the parity page
(``.github/scripts/build_parity_page.py``) must list every file under
``tests/r/tests/`` and does not yet have an R row for ``rdd``.  Move them there
when that row is added.

Built-in path: runs when ``rdrobust`` is not installed (as on CI) or when
``bandwidth_select="ik"``.

- ``rdd_builtin.json``: a base-R transcription of R rdrobust's conventional
  estimate and standard error at a given bandwidth (see the header of
  ``tests/r/generate-fixtures/rdd_builtin.R``), which agrees with the authors'
  Python rdrobust to machine precision.  The input puts the running variable on
  a 0.01 grid, so it has many tied values and, at h = 0.5, points exactly on the
  bandwidth edge.
- ``rdd_ik.json``: Imbens and Kalyanaraman's bandwidth (cemmap CWP05/10,
  Section 4.2) written out in base R, and the local linear estimate with an EHW
  standard error at that bandwidth.  The cutoff is not zero, the density of the
  running variable is not flat and the variance differs by side, so a selector
  that pools sides or ignores the cutoff location fails.
"""

from __future__ import annotations

import pandas as pd
import pytest

import verimetrics as vm
from tests.r.r_runner import read_r

pytestmark = pytest.mark.r

INPUT = pd.read_csv("tests/r/fixtures/inputs/rdd_builtin_input.csv")
IK_INPUT = pd.read_csv("tests/r/fixtures/inputs/rdd_ik_input.csv")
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


def test_rdd_ik_bandwidth_matches_r():
    ref = read_r("rdd_ik")
    res = vm.rdd(IK_INPUT, outcome="y", running="x", cutoff=ref["cutoff"],
                 bandwidth_select="ik", vcov="HC0")
    assert abs(res.bandwidth - ref["h"]) < R_TOL
    assert abs(res.effect - ref["effect"]) < R_TOL
    assert abs(res.se - ref["se_hc0"]) < R_TOL
    assert (res.n_left, res.n_right) == (ref["n_left"], ref["n_right"])
