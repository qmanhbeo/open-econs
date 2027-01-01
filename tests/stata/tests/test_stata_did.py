"""Stata parity tests for DiD."""

from __future__ import annotations

import numpy.testing as npt
import pytest

import verimetrics as vm

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

S_DID_BASIC = read_stata("did_basic")
S_DID_CLUSTER = read_stata("did_cluster")


def test_did_basic(df_did):
    r = vm.did("y ~ treat * post", data=df_did, treatment="treat", post="post")
    npt.assert_allclose(r.coefficients.values[-1], S_DID_BASIC["b_treatXpost"], rtol=1e-6)
    assert r.nobs == int(S_DID_BASIC["N"])


def test_did_cluster_se(df_did):
    r = vm.did("y ~ treat * post", data=df_did, treatment="treat", post="post",
               cluster="unit")
    npt.assert_allclose(r.std_errors.values[-1], S_DID_CLUSTER["se_treatXpost"], rtol=1e-6)
