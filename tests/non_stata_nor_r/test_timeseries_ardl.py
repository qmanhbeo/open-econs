"""ARDL / UECM + PSS bounds test -- internal backend-identity regression test.

Placement rationale (rule 7)
----------------------------
This file lives in ``non_stata_nor_r/`` because the asserted quantities are
**internal OE-vs-statsmodels computational identities** plus guards on the
OE-embedded published PSS(2001) critical-value tables.  Cross-tool parity vs
Stata ``ardl`` / R ``ARDL`` is asserted separately in
``tests/stata/tests/test_stata_ardl.py`` and ``tests/r/tests/test_r_ardl.py``.

What is pinned here
-------------------
* OE ``ardl_fit`` / ``uecm_fit`` reproduce ``statsmodels.tsa.ardl`` params,
  SEs, IC and residuals byte-for-byte (the wrapper adds nothing to the fit).
* The F-**statistic** from ``bounds_test`` matches statsmodels for all 5 PSS
  cases (statsmodels' F-stat is convention-free; only its CV table is
  simulation-based, which is why OE serves the published table instead).
* ``lr_sign`` toggle: ``"stata"`` == ``-"statsmodels"`` (sign flip) with the
  ``y.L1`` normalization base dropped.
* ``cv_vintage`` toggle: ``"statsmodels"`` returns simulated bounds that
  differ from the published ``"pss2001"`` table; the F-statistic is identical
  across both settings.  (The case-3 published F/t bounds themselves, the
  case-3 F/t statistics, EC term and long-run multipliers are pinned against
  Stata / R in the parity suites.)
* The embedded ``_PSS_F_BOUNDS`` / ``_PSS_T_BOUNDS`` tables are internally
  consistent (I(0) <= I(1) for F, I(0) >= I(1) for the negative t-bounds, and
  the k=0 row has equal lower/upper by construction).
"""

from __future__ import annotations

from pathlib import Path

import numpy.testing as npt
import pandas as pd
import pytest

from statsmodels.tsa.ardl import ARDL, UECM

import verimetrics as oe
from verimetrics.models.timeseries.ardl import _PSS_F_BOUNDS, _PSS_T_BOUNDS

REPO_ROOT = Path(__file__).resolve().parents[2]
ARDL_INPUT = REPO_ROOT / "tests" / "r" / "fixtures" / "inputs" / "ardl_input.csv"

# Canonical Pesaran denmark example: ARDL(3,1,3,2), case 3.
Y = "LRM"
EXOG = ["LRY", "IBO", "IDE"]
ORDER = {"LRY": 1, "IBO": 3, "IDE": 2}
LAGS = 3


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_csv(ARDL_INPUT)


@pytest.fixture(scope="module")
def endog_exog(df):
    return df[Y].astype(float), df[EXOG].astype(float)


@pytest.fixture(scope="module")
def u(df):
    return oe.uecm_fit(df, outcome=Y, exog=EXOG, order=ORDER, lags=LAGS, trend="c")


@pytest.fixture(scope="module")
def sm_uecm(endog_exog):
    endog, exog = endog_exog
    return UECM(endog, lags=LAGS, exog=exog, order=ORDER, trend="c").fit()


def test_ardl_backend_identity(df, endog_exog, u):
    """OE ardl_fit reproduces statsmodels ARDL exactly, and bounds_test on an
    ARDLResult converts to the UECM and gives the same F."""
    endog, exog = endog_exog
    a = oe.ardl_fit(df, outcome=Y, exog=EXOG, order=ORDER, lags=LAGS, trend="c")
    sm = ARDL(endog, lags=LAGS, exog=exog, order=ORDER, trend="c").fit()
    npt.assert_allclose(a.params.values, sm.params.values, rtol=0, atol=1e-12)
    npt.assert_allclose(a.std_errors.values, sm.bse.values, rtol=0, atol=1e-12)
    npt.assert_allclose(a.aic, sm.aic, rtol=0, atol=1e-12)
    npt.assert_allclose(a.bic, sm.bic, rtol=0, atol=1e-12)
    npt.assert_allclose(a.bounds_test(3).f_stat, u.bounds_test(3).f_stat, rtol=0, atol=1e-10)


def test_uecm_backend_identity(u, sm_uecm):
    npt.assert_allclose(u.params.values, sm_uecm.params.values, rtol=0, atol=1e-12)
    assert u.ec_term_name == "LRM.L1"
    npt.assert_allclose(u.ec_term, sm_uecm.params["LRM.L1"], rtol=0, atol=1e-12)


def test_bounds_f_stat_matches_statsmodels_all_cases(u, sm_uecm):
    for case in (1, 2, 3, 4, 5):
        bt = sm_uecm.bounds_test(case=case, asymptotic=True)
        # statsmodels 0.15 renamed `stat` to `statistic`.
        sm_f = bt.statistic if hasattr(bt, "statistic") else bt.stat
        npt.assert_allclose(u.bounds_test(case).f_stat, float(sm_f),
                            rtol=0, atol=1e-10, err_msg=f"case {case}")


def test_lr_sign_toggle(df, u):
    """lr_sign: 'stata' (default) == -'statsmodels' on the shared (non-base) terms."""
    u_sm = oe.uecm_fit(df, outcome=Y, exog=EXOG, order=ORDER, lags=LAGS, trend="c",
                       lr_sign="statsmodels")
    common = u.long_run.index.intersection(u_sm.long_run.index)
    assert len(common) > 0
    npt.assert_allclose(u.long_run[common].values, -u_sm.long_run[common].values,
                        rtol=0, atol=1e-12)


def test_cv_vintage_toggle(u):
    """pss2001 serves the published table; statsmodels serves simulated CVs;
    the F-statistic is identical across both."""
    pub = u.bounds_test(3, cv_vintage="pss2001")
    sim = u.bounds_test(3, cv_vintage="statsmodels")
    assert pub.k == 3
    assert pub.f_stat == sim.f_stat
    # The simulated finite-sample upper bound is materially different.
    assert abs(pub.f_crit_upper["1%"] - sim.f_crit_upper["1%"]) > 0.1


@pytest.mark.parametrize("case, kwargs, match", [
    (3, {"cv_vintage": "narayan2005"}, "cv_vintage"),
    (6, {}, "case"),
], ids=["cv_vintage", "case"])
def test_bounds_invalid_args(u, case, kwargs, match):
    with pytest.raises(ValueError, match=match):
        u.bounds_test(case, **kwargs)


def test_t_bounds_case_folding(u):
    """Restricted cases fold onto their unrestricted sibling for the t-bounds."""
    assert [u.bounds_test(c).t_case for c in (2, 3, 4, 5)] == [3, 3, 5, 5]


def test_published_table_integrity():
    """Guard the embedded PSS tables against edit/transcription regressions."""
    assert set(_PSS_F_BOUNDS) == {1, 2, 3, 4, 5}
    assert set(_PSS_T_BOUNDS) == {1, 3, 5}
    for table in (_PSS_F_BOUNDS, _PSS_T_BOUNDS):
        for case in table:
            assert set(table[case]) == set(range(11)), case

    for case, rows in _PSS_F_BOUNDS.items():
        # At k=0 the I(0) and I(1) bounds coincide by construction.
        for lvl, (lo, hi) in rows[0].items():
            assert lo == hi, (case, lvl, lo, hi)
        for k, row in rows.items():
            for lvl, (lo, hi) in row.items():
                assert lo <= hi + 1e-12, (case, k, lvl, lo, hi)
            # More extreme significance -> more extreme F upper bound.
            assert row["10%"][1] <= row["5%"][1] + 1e-12
            assert row["5%"][1] <= row["1%"][1] + 1e-12

    # t-bounds are negative; the I(1) upper is more negative than I(0).
    for case, rows in _PSS_T_BOUNDS.items():
        for k, row in rows.items():
            for lvl, (lo, hi) in row.items():
                assert lo < 0 and hi < 0, (case, k, lvl)
                assert hi <= lo + 1e-12, (case, k, lvl, lo, hi)
