"""Stata parity tests for Staggered DiD (SSC: csdid).

Cell-by-cell ATT(g,t) and SE parity, plus aggregated ATT/SE parity, read live
from Stata-generated .dta fixtures via ``read_stata``.  Every expected value is
loaded once at module level (cached) from ``did_cs.dta`` /
``did_cs_unbalanced.dta``; the aggregated SE is recomputed in Stata from
csdid's per-entity RIF using verimetrics' exact aggregation formula.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe

from ..stata_runner import INPUTS_DIR, read_stata

pytestmark = pytest.mark.stata

RTOL = 1e-6

# Load Stata ground truth once per module (cached), not per test method.
S = read_stata("did_cs")
S_U = read_stata("did_cs_unbalanced")

# Post-treatment cells of cohort g=3 and their fixture key suffixes.
_CELLS = {(3, 3): "g3_t2_3", (3, 4): "g3_t2_4"}


def _balanced(df_panel: pd.DataFrame) -> pd.DataFrame:
    # Only keep entities 0-19 (gvar=0 never-treated + gvar=3 treated at t=3).
    # Entities 20-29 (gvar=5, treated at t=5) are excluded because they never
    # turn on in the data (max time=4), and csdid handles them via explicit
    # gvar, not via the treatment indicator.
    df = df_panel[df_panel["entity"] < 20].copy()
    df["treat"] = 0.0
    df.loc[(df["entity"] >= 10) & (df["time"] >= 3), "treat"] = 1.0
    return df


def _unbalanced(_df_panel: pd.DataFrame) -> pd.DataFrame:
    # 15 never-treated + 8 g=3 (treated at t=3) + 7 g=5 (treated at t=5).
    # Exclude gvar=5 entities (23-29) — they have no post-treatment periods.
    df = pd.read_csv(INPUTS_DIR / "df_panel_unbalanced.csv")
    df = df[df["entity"] < 23].copy()
    df["treat"] = 0.0
    df.loc[(df["entity"] >= 15) & (df["time"] >= 3), "treat"] = 1.0
    return df


@pytest.mark.parametrize(
    ("make_df", "stata"),
    [(_balanced, S), (_unbalanced, S_U)],
    ids=["balanced", "unbalanced"],
)
def test_csdid_dripw_with_covariates(df_panel, make_df, stata):
    """Doubly-robust (dripw) with covariates x, z — parity with csdid.

    Only cells from cohort g=3 are compared (g=5 has no post-treatment periods
    in the data).  Cell ATT/SE, the simple aggregated ATT (weighted average of
    post-treatment cells using csdid weights) and the aggregated SE.

    The aggregated SE matches csdid's influence-function aggregation, i.e.
    ``csdid y x z, saverif(rif)`` + ``csdid_stats simple`` (and the ``did`` R
    package's aggte(type="simple"), getSE = sqrt(mean(if^2)/n)): 0.41781627
    balanced, 0.62720813 unbalanced.  NOTE: Stata's ``csdid_estat simple`` is
    buggy in csdid v1.6/v1.58 — it mis-reports (0.7479047 = the first
    pre-treatment cell's SE balanced; 0.47824472 unbalanced).  Do not compare
    against ``csdid_estat simple``.
    """
    r = oe.did_cs(
        make_df(df_panel), outcome="y", entity="entity", time="time", treatment="treat",
        covariates=["x", "z"], method="dripw", control_cohorts="never_treated",
    )
    gt = r.att_group_time
    assert len(gt) == 2  # 2 post-treatment cells
    att = {(int(c.cohort), int(c.time)): c.att for c in gt.itertuples()}
    se = {(int(c.cohort), int(c.time)): c.se for c in gt.itertuples()}

    b = [stata[f"b_{k}"] for k in _CELLS.values()]
    w = [stata[f"w_{k}"] for k in _CELLS.values()]
    npt.assert_allclose(
        [*(att[c] for c in _CELLS), *(se[c] for c in _CELLS), r.att, r.att_se],
        [*b, *(stata[f"se_{k}"] for k in _CELLS.values()),
         np.average(b, weights=w), stata["agg_se"]],
        rtol=RTOL,
    )
