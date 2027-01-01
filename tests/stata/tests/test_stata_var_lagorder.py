"""Stata parity tests for VAR IC and lag-order selection.

IC convention
-------------
OE's default ``var_fit()`` returns Stata-convention AIC/BIC/HQIC:
``AIC = ln(det(Sigma_ml)) + K*ln(2pi) + K + 2*k/T`` (matching
Stata ``estat ic`` after ``var``).  The ``lutstats`` variants
exclude deterministic terms (matching Stata ``lutstats`` option).

OE's ``var_select_order()`` uses the standard per-lag statsmodels IC
convention (no ``K*ln(2pi)+K`` offset), matching R ``VARselect`` and
statsmodels ``VAR.select_order()``.  This is for internal lag
comparison only — not directly comparable to Stata ``estat ic`` values
because the effective sample sizes differ (Lütkepohl common-sample offset
vs Stata's per-lag full-sample estimation).

Fixture
-------
``tests/stata/fixtures/expected/var_basic.dta`` stores ``ll_var``,
``aic_var``, ``bic_var``, ``hqic_var`` from ``var y1 y2, lags(1/2) /
estat ic``.  ``bic_var = e(N) * e(sbic)`` (total BIC, not per-obs).

Source
------
- Stata ``var.ado`` line 297: ``aic = -2*(ll/T) + 2*tparms/T``
- Stata ``_qsur.ado`` line 266: ``ll = -0.5*T*(K*ln(2pi) + ln(det(Sigma_ml)) + K)``
- Statsmodels ``VARResults.aic``: ``ln(det(Sigma_u_mle)) + 2*free_params/T``
- Offset ``K*ln(2pi) + K`` bridges the two (verified to 7.4e-9).
- Stata ``varsoc.ado`` lines 352-354: each lag is a separate ``var``
  estimation (same semantics as ``estat ic``, no common-sample offset).
"""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

# Module-level fixture cache
S_VAR = read_stata("var_basic")
DF_VAR_INPUT = pd.read_csv("tests/r/fixtures/inputs/var_input.csv")


def test_var_ic_lag2_matches_stata_estat_ic():
    """``var_fit(2)`` LL / AIC / BIC / HQIC vs Stata ``var y1 y2, lags(1/2)`` +
    ``estat ic`` (full-sample estimation, Stata IC convention with the
    ``K*ln(2pi)+K`` offset).

    ``var_fit`` BIC is per-obs (Stata convention); the fixture stores
    ``e(N) * e(sbic)`` = total BIC, so it is compared as ``bic * nobs``.
    Lag *selection* (``var_select_order``) is pinned against R ``VARselect`` in
    ``tests/r/tests/test_r_var_lagorder.py``.
    """
    r = oe.var_fit(DF_VAR_INPUT, lags=2, trend="c")
    npt.assert_allclose(
        [r.llf, r.aic, r.bic * r.nobs, r.hqic],
        [S_VAR["ll_var"], S_VAR["aic_var"], S_VAR["bic_var"], S_VAR["hqic_var"]],
        rtol=1e-6,
    )
