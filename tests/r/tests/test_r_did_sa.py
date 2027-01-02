"""R parity tests for Sun & Abraham (2021) Interaction-Weighted DID.

Validates OE's ``did_sa()`` against R ``fixest::sunab()`` (v0.14.2)
on a staggered DiD panel with 3 treated cohorts and never-treated entities.

Fixture input: ``did_sa_input.csv`` (150 rows, 30 entities, 5 periods;
entities 0-4,20-29 never-treated; 5-9 cohort=2; 10-14 cohort=3; 15-19 cohort=4).

R parity anchor: fixest::sunab() v0.14.2.  No Stata anchor exists for D13.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.models.linear.fe import _count_absorbed_dof

from ..r_runner import read_r

pytestmark = pytest.mark.r

RTOL = 1e-6

# Load R ground truth once per module (cached).
R_SUNABRAHAM = read_r("did_sa")

INPUT_CSV = (
    Path(__file__).resolve().parents[2]
    / "r" / "fixtures" / "inputs" / "did_sa_input.csv"
)


def _oe_result() -> vm.SaDiDResult:
    """Run did_sa() on the shared staggered-DiD panel."""
    df = pd.read_csv(INPUT_CSV)
    return vm.did_sa(
        data=df,
        outcome="y",
        cohort="cohort",
        period="time",
        ref_period=-1,
        entity="entity",
        time="time",
        cluster="entity",
        covariates=["x"],
    )


@pytest.fixture(scope="module")
def res():
    return _oe_result()


R = R_SUNABRAHAM


def test_att_and_fit_stats(res):
    # OE nobs = total data rows (150); R N = estimation sample (75).
    # The estimation sample is the treated-only subset after dropping
    # never-treated (NA cohort) observations.
    assert res.nobs == 150
    assert R["N"] == 75
    # R["r_squared"] is not fixest's r2(): did_sa.R computes
    # 1 - sigma2 * (N - nparams) / (TSS / (N - 1)) over every row, the same
    # wrong formula verimetrics used. R-squared is checked against lm() in
    # tests/non_stata_nor_r/test_did_sa_refs.py::test_r_squared_is_fixest_r2;
    # fix did_sa.R to r2(est, "r2") when the fixture is next regenerated.
    npt.assert_allclose(
        [res.att, res.att_se, res.att_t_stat, res.att_p_value, res.sigma2],
        [R["att"], R["se"], R["t_stat"], R["p_value"], R["sigma2"]],
        rtol=RTOL,
    )


def test_raw_coefficients_and_vce(res):
    """Raw coefficient vector (9 elements) and clustered 9x9 VCE."""
    assert list(res.coefficients.index) == R["raw_coef_names"]
    npt.assert_allclose(res.coefficients.values, np.array(R["raw_coefficients"]),
                        rtol=RTOL)
    V_oe = res.vcov().values
    V_r = np.array(R["vce_clustered"]).reshape(R["vce_nrow"], R["vce_ncol"])
    assert V_oe.shape == (9, 9)
    npt.assert_allclose(V_oe, V_r, rtol=RTOL)


def test_collinear_variable_names(res):
    """OE's collinear detection matches R's collin.var.

    OE's kept names are the 9 non-collinear coefficients; the full model has
    12 dummies + x = 13, rebuilt from the fixture (raw_coef_names +
    collin_vars).  Collinear names = full set minus kept.
    """
    all_dummy_names = R["collin_vars"] + [
        n for n in R["raw_coef_names"] if n != "x"
    ]
    full_set = {"x"} | set(all_dummy_names)
    assert sorted(full_set - set(res.coefficients.index)) == sorted(R["collin_vars"])


def test_dof(res):
    """Regression guard: nparams = 9 estimated + 19 absorbed = 28, matching R;
    residual df = N_est - nparams = 75 - 28 = 47."""
    k = res.coefficients.shape[0]
    df = pd.read_csv(INPUT_CSV)
    keep_mask = df["cohort"].notna().values
    n_absorbed = _count_absorbed_dof(df.loc[df.index[keep_mask]], ["entity", "time"])
    assert k + n_absorbed == R["nparams"] == 28
    assert int(keep_mask.sum()) - (k + n_absorbed) == 47


def test_period_and_cohort_aggregates(res):
    assert res.period_names == R["period_names"]
    assert res.cohort_names == R["cohort_names"]
    npt.assert_allclose(res.period_coefs, np.array(R["period_coefs"]), rtol=RTOL)
    npt.assert_allclose(res.period_ses, np.array(R["period_ses"]), rtol=RTOL)
    npt.assert_allclose(res.cohort_coefs, np.array(R["cohort_coefs"]), rtol=RTOL)
    npt.assert_allclose(res.cohort_ses, np.array(R["cohort_ses"]), rtol=RTOL)


def test_tidy_and_summary(res):
    assert res.tidy().shape == (9, 7)
    s = res.summary()
    assert "Sun" in s and "ATT" in s
