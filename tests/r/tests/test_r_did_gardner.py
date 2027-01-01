"""R parity tests for Gardner (2022) DID2S.

Validates OE's ``did_gardner()`` against R ``did2s::did2s()`` (v1.2.1) on
the same balanced panel used by the staggered-DiD tests.  Entities 0-9 are
never-treated; entities 10-19 are treated at time >= 3.

The Gardner DID2S estimator uses a two-stage IF for cluster-robust SEs:
    IF = IF_fs - IF_ss
where IF_fs accounts for first-stage estimation uncertainty.  A naive
single-stage cluster-robust VCE (IF_ss only) will underestimate the SE.
Source-confirmed against R ``did2s:::did2s()``.

No Stata anchor exists for Gardner DID2S.  The sole parity anchor is R
``did2s`` package v1.2.1.

References
----------
Gardner, John. 2022. "Two-Stage Differences in Differences."
arXiv:2207.05943. Working paper.
"""

from __future__ import annotations

from pathlib import Path

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe

from ..r_runner import read_r

pytestmark = pytest.mark.r

RTOL = 1e-6

# Load R ground truth once per module (cached).
R_GARDNER = read_r("did_gardner")

INPUT_CSV = (
    Path(__file__).resolve().parents[2]
    / "r" / "fixtures" / "inputs" / "did_gardner_input.csv"
)


def _oe_result() -> oe.GardnerResult:
    """Run did_gardner() on the shared balanced panel."""
    df = pd.read_csv(INPUT_CSV)
    df["treat"] = (
        (df["entity"] >= 10) & (df["entity"] < 20) & (df["time"] >= 3)
    ).astype(int)
    return oe.did_gardner(
        data=df,
        outcome="y",
        first_stage="0 + C(entity) + C(time)",
        second_stage="treat",
        treatment="treat",
        cluster="entity",
    )


@pytest.fixture(scope="module")
def res():
    return _oe_result()


def test_gardner_matches_r(res):
    """ATT, SE, inference, fit stats and the cluster-robust VCE vs did2s.

    The VCE is the critical check: the two-stage IF must include IF_fs
    (first-stage estimation uncertainty).  A naive single-stage VCE would give
    ~0.1757 instead of the correct 0.2526.
    """
    r = R_GARDNER
    assert res.nobs == r["N"]
    assert list(res.coefficients.index) == [r["coef_names"]]
    npt.assert_allclose(
        [res.att, res.att_se, res.att_t_stat, res.att_p_value, res.r_squared,
         res.adj_r_squared, res.sigma2, res.coefficients.values[0],
         res.std_errors.values[0], res.vcov().values[0, 0]],
        [r["att"], r["se"], r["t_stat"], r["p_value"], r["r_squared"],
         r["adj_r_squared"], r["sigma2"], r["att"], r["se"],
         r["vce_clustered"][0]],
        rtol=RTOL,
    )


def test_tidy_and_summary(res):
    assert res.tidy().shape == (1, 7)
    s = res.summary()
    assert "Gardner" in s and "ATT" in s
