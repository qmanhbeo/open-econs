"""Stata parity tests for the McCrary / Cattaneo-Jansson-Ma density test.

Both the ``backend="rddensity"`` wrapper and the from-source ``backend="builtin"``
path are validated *directly* against Stata's ``rddensity`` output (not merely
against each other), satisfying the project's independent-parity requirement.
The bandwidths selected by Stata are fed to both paths so the comparison
isolates the estimator math - the same convention used by
``tests/stata/test_stata_rdd.py``.
"""

from __future__ import annotations

import sys as _sys
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.models.causal.rdd import _RDENSITY

from ..stata_runner import INPUTS_DIR, read_stata

pytestmark = pytest.mark.stata

_THIS = _sys.modules[__name__]

S = None
H = None


@pytest.fixture(scope="session", autouse=True)
def _load_stata_density_fixture() -> None:
    """Load the Stata ``rddensity`` reference at setup, not import time.

    Running Stata via ``read_stata`` during collection disrupted sibling
    conftest fixture registration when this module was collected before
    others in ``tests/stata/``.
    """
    s = read_stata("rdd_density")
    _THIS.S = s
    _THIS.H = (s["h_l"], s["h_r"])
    yield


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "rddensity",
            marks=pytest.mark.skipif(not _RDENSITY, reason="rddensity package not installed"),
        ),
        # From-source estimator, validated directly against Stata rddensity.
        "builtin",
    ],
)
def test_density_test_matches_stata(backend):
    df = pd.read_csv(INPUTS_DIR / "df_rdd_density.csv")
    r = vm.density_test(df, running="x", cutoff=0.0, backend=backend, h=H)
    for name, key in [
        ("theta", "theta"), ("se", "se"), ("z_stat", "z"), ("p_value", "p"),
        ("fhat_left", "fhat_l"), ("fhat_right", "fhat_r"),
    ]:
        assert abs(getattr(r, name) - S[key]) < 1e-6, name
    assert abs(r.h_left - S["h_l"]) < 1e-8
    assert abs(r.h_right - S["h_r"]) < 1e-8
    assert r.n_left == int(S["n_l"])
    assert r.n_right == int(S["n_r"])
