"""R parity tests for Staggered DiD (R: did::att_gt + did::aggte).

Cell-by-cell ATT(g,t) and SE parity, plus aggregated ATT/SE parity, read from
R-generated JSON fixtures via ``r_runner.read_r``.  Every expected value is
loaded once at module level (cached).

D9 R parity anchor: validates OE's CS2021 DR-DiD implementation against the
estimator's own reference implementation (R ``did`` package v2.5.1,
Callaway & Sant'Anna 2021).  The three-way comparison (OE / Stata ``csdid`` /
R ``did``) is documented in the did() kickoff brief.

Source: R ``did`` package v2.5.1, ``att_gt()`` with ``est_method="dr"``,
``control_group="nevertreated"``, ``base_period="varying"``.
Aggregation: ``aggte(type="simple")`` for the overall ATT/SE.
"""

from __future__ import annotations

from pathlib import Path

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..r_runner import read_r

pytestmark = pytest.mark.r

RTOL = 1e-6

# Load R ground truth once per module (cached).
R_BAL = read_r("did_cs_balanced")
R_UNBAL = read_r("did_cs_unbalanced")


_INPUTS = Path(__file__).resolve().parents[2] / "stata" / "fixtures" / "inputs"

# panel -> (input csv, entity cutoff, first treated entity, R fixture)
#   balanced:   20 entities, g=3 treated at t=3, g=5 entities 20-29 excluded.
#   unbalanced: 23 entities, 15 never-treated + 8 g=3
#               (R ``att_gt(allow_unbalanced_panel=TRUE)``).
_PANELS = {
    "balanced": ("df_panel.csv", 20, 10, R_BAL),
    "unbalanced": ("df_panel_unbalanced.csv", 23, 15, R_UNBAL),
}


@pytest.fixture(scope="module", params=list(_PANELS))
def case(request):
    fname, n_ent, first_treated, ref = _PANELS[request.param]
    df = pd.read_csv(_INPUTS / fname)
    df = df[df["entity"] < n_ent].copy()
    df["treat"] = 0.0
    df.loc[(df["entity"] >= first_treated) & (df["time"] >= 3), "treat"] = 1.0
    res = vm.did_cs(
        df, outcome="y", entity="entity", time="time", treatment="treat",
        covariates=["x", "z"], method="dripw",
        control_cohorts="never_treated",
    )
    return res, ref


def test_att_gt_and_simple_aggregate_match_r(case):
    """DR-DiD (dripw, covariates x, z) cell ATT/SE and aggte(type="simple")."""
    res, ref = case
    gt = res.att_group_time
    assert len(gt) == 2
    cells = {(int(r.cohort), int(r.time)): (r.att, r.se) for r in gt.itertuples()}
    got = [cells[(3, 3)][0], cells[(3, 4)][0], cells[(3, 3)][1], cells[(3, 4)][1],
           res.att, res.att_se]
    want = [ref["b_g3_t2_3"], ref["b_g3_t3_4"], ref["se_g3_t2_3"], ref["se_g3_t3_4"],
            ref["agg_att_simple"], ref["agg_se_simple"]]
    npt.assert_allclose(got, want, rtol=RTOL)
