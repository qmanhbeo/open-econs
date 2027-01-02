"""R parity for rdd(bandwidth_select="ik").

Ground truth: ``tests/r/fixtures/expected/rdd_ik.json``, Imbens and
Kalyanaraman's bandwidth (cemmap CWP05/10, Section 4.2) written out in base R,
and the local linear estimate with an EHW standard error at that bandwidth.
The cutoff is not zero, the density of the running variable is not flat and the
variance differs by side, so a selector that pools sides or ignores the cutoff
location fails.
"""

from __future__ import annotations

import pandas as pd
import pytest

import verimetrics as vm
from ..r_runner import read_r

pytestmark = pytest.mark.r

INPUT = pd.read_csv("tests/r/fixtures/inputs/rdd_ik_input.csv")
R_TOL = 1e-6


def test_rdd_ik_bandwidth_matches_r():
    ref = read_r("rdd_ik")
    res = vm.rdd(INPUT, outcome="y", running="x", cutoff=ref["cutoff"],
                 bandwidth_select="ik", vcov="HC0")
    assert abs(res.bandwidth - ref["h"]) < R_TOL
    assert abs(res.effect - ref["effect"]) < R_TOL
    assert abs(res.se - ref["se_hc0"]) < R_TOL
    assert (res.n_left, res.n_right) == (ref["n_left"], ref["n_right"])
