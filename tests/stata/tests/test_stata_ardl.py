"""Stata parity tests for the ARDL/UECM PSS bounds test.

Source-verified against ``c:\\ado\\plus\\a\\ardl.ado`` (v1.0.6) and the
PSS (2001) published critical-value table (``ardlbounds, table nosurfreg``,
``nsource=pssmith`` — NOT Narayan, since no ``n()`` option is passed).

Canonical example: denmark data ``LRM ~ LRY + IBO + IDE`` with
``lags(3 1 3 2)``, PSS case 3 (unrestricted constant).

e(b) layout (EC representation)
-------------------------------
``ardl ..., ec`` returns ``e(b)`` with three equation blocks:

  * ``ADJ:``  — the EC / speed-of-adjustment term, coef on ``L.depvar``
               (here ``L.lrm``); position 1 of ``e(b)``.
  * ``LR:``   — long-run (level) coefficients on the level regressors
               ``L.lry L.ibo L.ide``; positions 2,3,4 of ``e(b)``.
  * ``SR:``   — short-run (difference) coefficients.

The LR coefficients are equation-qualified (``LR:L.lry`` etc.) and cannot be
addressed with bare ``_b[L.lry]``; the fixture extracts them by matrix
position.

Critical-value matrix layout
----------------------------
``e(F_critval)`` and ``e(t_critval)`` are 1 x 8:

  col 1=10%lo 2=10%hi 3=5%lo 4=5%hi 5=2.5%lo 6=2.5%hi 7=1%lo 8=1%hi

For case 3 (k=3) the PSS(2001) F- and t-tables contain a 2.5% row, and Stata
returns it (stored as ``f_cv_lower_25`` / ``f_cv_upper_25`` / ``t_cv_lower_25``
/ ``t_cv_upper_25`` in the fixture).  OE exposes 2.5% when ``bounds_test`` is
called with ``signif`` including ``0.025``; the 2.5% class below does exactly
that and asserts it at 1e-6.

Full-precision fixture (rule 18 footgun — resolved)
---------------------------------------------------
Every asserted quantity — ``e(F_pss)``, ``e(t_pss)``, the EC term, the LR
multipliers, and ALL critical values — matches OE (= R = statsmodels) to well
within 1e-6.  An earlier apparent ~1e-5 Stata-vs-statsmodels gap on F/t/EC/LR
was a *fixture-generation* artifact: ``import delimited`` defaults to reading
numeric columns as single-precision ``float``, truncating the (near-collinear,
R^2=0.988) inputs.  The generator now issues ``set type double`` before import,
restoring machine-precision parity.  See ``methodology/timeseries/ardl.md``.
All assertions are at ``atol=1e-6`` — nothing is loosened.
"""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

from verimetrics.models.timeseries.ardl import uecm_fit

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

# Module-level fixture cache (Stata as ground truth)
STATA = read_stata("ardl")
DF = pd.read_csv("tests/r/fixtures/inputs/ardl_input.csv")


@pytest.fixture(scope="module")
def model():
    """Estimate the UECM (case 3)."""
    return uecm_fit(
        DF,
        outcome="LRM",
        exog=["LRY", "IBO", "IDE"],
        order={"LRY": 1, "IBO": 3, "IDE": 2},
        lags=3,
        trend="c",
    )


def test_bounds_stats_and_coefficients(model):
    """PSS F/t statistics, EC term and long-run multipliers vs ``ardl ..., ec``."""
    bt = model.bounds_test(3, signif=(0.10, 0.05, 0.01))
    npt.assert_allclose(
        [bt.f_stat, bt.t_stat, model.ec_term,
         model.long_run["LRY"], model.long_run["IBO"], model.long_run["IDE"]],
        [STATA["f_stat"], STATA["t_stat"], STATA["ec_term"],
         STATA["lr_LRY"], STATA["lr_IBO"], STATA["lr_IDE"]],
        rtol=0, atol=1e-6,
    )


@pytest.mark.parametrize(
    ("signif", "levels"),
    [((0.10, 0.05, 0.01), ["10", "5", "1"]), ((0.025,), ["2.5"])],
    ids=["10-5-1", "2.5"],
)
def test_critical_values(model, signif, levels):
    """F and t lower/upper bounds vs Stata ``e(F_critval)`` / ``e(t_critval)``
    (PSS 2001); 2.5% is exposed when ``signif`` includes 0.025."""
    bt = model.bounds_test(3, signif=signif)
    actual, expected = [], []
    for lvl in levels:
        key = lvl.replace(".", "")
        for stat in ("f", "t"):
            actual += [getattr(bt, f"{stat}_crit_lower")[f"{lvl}%"],
                       getattr(bt, f"{stat}_crit_upper")[f"{lvl}%"]]
            expected += [STATA[f"{stat}_cv_lower_{key}"], STATA[f"{stat}_cv_upper_{key}"]]
    npt.assert_allclose(actual, expected, rtol=0, atol=1e-6)
