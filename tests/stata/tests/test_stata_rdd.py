"""Stata parity tests for RDD (SSC: rdrobust).

With the rdrobust backend (default), OE matches Stata to machine precision.
Tests feed the Stata-computed bandwidth to ``vm.rdd()`` so that the only
difference is the coefficient and SE estimators — which should be identical
when the same specification (separate-side local linear, triangular kernel)
and variance estimator (NN) are used.
"""

from __future__ import annotations

import pytest

import verimetrics as vm

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

S_RDD_SHARP = read_stata("rdd_sharp")
S_RDD_FUZZY = read_stata("rdd_fuzzy")


def test_rdd_sharp(df_rdd):
    s = S_RDD_SHARP
    r = vm.rdd(df_rdd, outcome="y_sharp", running="x", cutoff=0.0, bandwidth=s["bw"])
    assert abs(r.effect - s["coef"]) < 5e-8
    assert abs(r.se - s["se"]) < 1e-7
    assert abs(r.bandwidth - s["bw"]) < 5e-8


def test_rdd_fuzzy(df_rdd):
    s = S_RDD_FUZZY
    r = vm.rdd(df_rdd, outcome="y_fuzzy", running="x", cutoff=0.0,
               treatment="treat", fuzzy=True, bandwidth=s["bw"])
    assert abs(r.effect - s["coef"]) < 5e-8
    assert abs(r.se - s["se"]) < 1e-7
