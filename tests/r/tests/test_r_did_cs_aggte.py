"""R parity tests for Staggered DiD aggte() — dynamic/group/calendar aggregation.

Validates OE's ``CsDiDResult.aggte()`` against R ``did::aggte()`` on the
same fixture data used by the existing staggered-DiD R parity tests.  Three
aggregation types are tested: ``dynamic`` (event-time), ``group`` (cohort), and
``calendar`` (time period).

No Stata anchor exists for ``aggte()`` — Stata's ``csdid`` does not implement
dynamic/group/calendar aggregation.  The sole parity anchor is R ``did``
package v2.5.1, ``aggte()`` with ``est_method="dr"``.

References
----------
Callaway, Brantly and Pedro H.C. Sant'Anna. 2021.
"Difference-in-Differences with Multiple Time Periods."
*Journal of Econometrics*, Vol. 225, No. 2, pp. 200-230.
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
R_BAL = read_r("did_cs_balanced")
R_UNBAL = read_r("did_cs_unbalanced")

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "stata" / "fixtures" / "inputs"


def _oe_result(fname: str, n_ent: int, first_treated: int) -> oe.CsDiDResult:
    df = pd.read_csv(FIXTURES_DIR / fname)
    df = df[df["entity"] < n_ent].copy()
    df["treat"] = 0.0
    df.loc[(df["entity"] >= first_treated) & (df["time"] >= 3), "treat"] = 1.0
    return oe.did_cs(
        df, outcome="y", entity="entity", time="time", treatment="treat",
        covariates=["x", "z"], method="dripw",
        control_cohorts="never_treated",
    )


@pytest.fixture(scope="module")
def results():
    return {
        "balanced": (_oe_result("df_panel.csv", 20, 10), R_BAL),
        "unbalanced": (_oe_result("df_panel_unbalanced.csv", 23, 15), R_UNBAL),
    }


# type -> (att_by index column, {index value: R key suffix})
# dynamic: only post-treatment event times (e >= 0) are validated; OE does not
# compute the pre-treatment cells that R includes in its dynamic output.
# group: single treated cohort (g=3), so group ATT equals the overall ATT.
_LEVELS = {
    "dynamic": ("lead", {0: "e0", 1: "e1"}),
    "group": ("cohort", {3: "g3"}),
    "calendar": ("time", {3: "t3", 4: "t4"}),
}


@pytest.mark.parametrize("agg_type", list(_LEVELS))
@pytest.mark.parametrize("panel", ["balanced", "unbalanced"])
def test_aggte_matches_r(results, panel, agg_type):
    """R ``did::aggte(type=...)``: overall and per-level ATT/SE."""
    res, ref = results[panel]
    agg = res.aggte(type=agg_type)
    assert agg.type == agg_type
    col, levels = _LEVELS[agg_type]
    assert len(agg.att_by) == len(levels)
    by = agg.att_by.set_index(col)
    got = [agg.att, agg.se]
    want = [ref[f"agg_{agg_type}_overall_att"], ref[f"agg_{agg_type}_overall_se"]]
    for lvl, sfx in levels.items():
        got += [by.loc[lvl, "att"], by.loc[lvl, "se"]]
        want += [ref[f"agg_{agg_type}_att_{sfx}"], ref[f"agg_{agg_type}_se_{sfx}"]]
    npt.assert_allclose(got, want, rtol=RTOL)


def test_invalid_type(results):
    with pytest.raises(ValueError, match="type must be one of"):
        results["balanced"][0].aggte(type="invalid")
