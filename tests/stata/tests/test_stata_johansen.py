"""Stata parity tests for Johansen cointegration (all 5 cases).

Fixture
-------
``tests/stata/fixtures/expected/var_basic.dta`` stores trace and
max-eigenvalue statistics for all 5 Johansen deterministic-term cases,
plus Osterwald-Lenum (1992) 5% critical values from Stata's
``_vecgetcv.ado``.

All test statistics match Stata to ≤3.6e-7 (verified via
``vecrank, lags(2) trend(...)`` for each case).  CVs match exactly.

The ``k_ar_diff`` mapping is: Stata ``vecrank, lags(2)`` → VAR order
p=2 → statsmodels ``k_ar_diff = p - 1 = 1`` (source-confirmed:
``_vecu.ado`` L89-90: ``local pm1 = 'p' - 1``).

CV-table regression test
------------------------
Case 2 O-L maxeig CV at 5% must equal 15.67 (the Stata ``rconst``
column), not 11.44 (the ``none`` column).  This protects against a
silent revert of the ``_OL_MAXEIG["rconst"]`` copy-paste bug that was
fixed in the prior session.
"""

from __future__ import annotations

import functools

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

# Module-level fixture cache
S_VAR = read_stata("var_basic")
DF_VAR_INPUT = pd.read_csv("tests/r/fixtures/inputs/var_input.csv")

# Tolerance: ≤1e-6 for test statistics (rule 2)
RTOL = 1e-6


@functools.cache
def _johansen(case: int):
    return vm.johansen_cointegration(DF_VAR_INPUT, case=case, k_ar_diff=1, signif=0.05)


@pytest.mark.parametrize(
    "case",
    [
        1,  # trend(none) — no deterministic term (det_order=-1)
        2,  # trend(rconstant) — restricted constant
        3,  # trend(constant) — unrestricted constant (det_order=0)
        4,  # trend(rtrend) — restricted trend
        5,  # trend(trend) — unrestricted trend (det_order=1)
    ],
)
def test_johansen_case(case):
    """Trace / max-eig statistics and O-L 5% CVs for r=0,1 vs Stata ``vecrank``.

    Fixture keys ``_r1``/``_r2`` are rows 0/1 (H0: rank <= 0 / <= 1).
    """
    r = _johansen(case)
    actual, expected = [], []
    for i, rk in enumerate(("r1", "r2")):
        actual += [r.trace_stat.iloc[i], r.max_eig_stat.iloc[i],
                   r.cvt.iloc[i, 1], r.cvm.iloc[i, 1]]
        expected += [S_VAR[f"trace_case{case}_{rk}"], S_VAR[f"maxeig_case{case}_{rk}"],
                     S_VAR[f"cv_trace5_case{case}_{rk}"], S_VAR[f"cv_maxeig5_case{case}_{rk}"]]
    npt.assert_allclose(actual, expected, rtol=RTOL)


def test_case2_cv_is_rconst_column():
    """Regression: Case 2 O-L 5% CVs at K-r=2 (r=0) must be the ``rconst`` column
    (maxeig 15.67, trace 19.96), not the ``none`` column (maxeig 11.44).

    Protects against a silent revert of the ``_OL_MAXEIG["rconst"]`` copy-paste
    bug; hard-coded so it also survives a fixture regeneration.
    """
    r = _johansen(2)
    assert r.cvm.iloc[0, 1] == pytest.approx(15.67, abs=1e-6)
    assert r.cvm.iloc[0, 1] != pytest.approx(11.44, abs=0.01)
    assert r.cvt.iloc[0, 1] == pytest.approx(19.96, abs=1e-6)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Documented CV-table disparity (docs/var-vecm-backend-recon.md §2.3, "
        "Decision 1). OE's default cvt/cvm use Osterwald-Lenum (1992) to match "
        "Stata vecrank / R urca; statsmodels' native coint_johansen returns the "
        "MacKinnon-Haug-Michelis (1996) surface. Case 3, r=0, 5% trace: O-L = "
        "15.41 vs MacKinnon = 15.4943 (gap ~0.084 >> 1e-6). OE surfaces the "
        "MacKinnon table as cvt_mackinnon/cvm_mackinnon; the two are not equal. "
        "Intentionally not unified (would flip rank selection)."
    ),
)
@pytest.mark.parametrize(("ol", "mackinnon"), [("cvt", "cvt_mackinnon"), ("cvm", "cvm_mackinnon")],
                         ids=["trace_5pc_r0", "maxeig_5pc_r0"])
def test_ol_vs_mackinnon(ol, mackinnon):
    """OE default CVs do NOT equal statsmodels' native MacKinnon CVs.

    This is a source-confirmed convention split, not a bug. The xfail marks
    exactly what is left: a parity assertion that holds only if OE abandoned
    its O-L default. It fails today and is expected to stay failed until the
    lead decides to change the authoritative table.
    """
    r = _johansen(3)
    npt.assert_allclose(getattr(r, ol).iloc[0, 1], getattr(r, mackinnon).iloc[0, 1], rtol=1e-6)
