"""R (urca) parity tests for the unit-root / stationarity suite.

Engine coverage
---------------
* ``kpss`` and ``zivot_andrews`` are **R-only** here: neither has a Stata base
  command (KPSS is SSC-community only; ZA has no Stata base).  R ``urca`` is the
  sole external anchor.
* ``adf`` and ``pp`` are asserted as **OE-vs-R statistic equality** (cross-tool),
  complementing the Stata p-value anchor in
  ``tests/stata/tests/test_timeseries_adf_pp.py``.

Why the statistic (not a p-value) is the R anchor
-------------------------------------------------
``urca`` surfaces no MacKinnon p-value, so the test *statistic* is the only
available cross-tool anchor on the R side (judgment call 3).  The formal
p-value anchor remains the Stata side.  Do not read the absence of a p-value
assertion here as an inconsistency -- it is a documented source limitation.

KPSS has two separate checks (judgment call 1):
  1. matched bandwidth (in ``test_statistics_match_urca``) -- a genuine cross-tool *computational-
     equivalence* check: OE ``kpss(lags=4)`` vs R ``ur.kpss(lag="short")``.
     ``ur.kpss`` cannot take an arbitrary integer lag (only ``"short"`` /
     ``"long"``), so matching its bandwidth and comparing the statistic is the
     correct shape of the test -- NOT a tolerance relaxation.
  2. ``test_kpss_default_config`` -- a self-consistency regression guard pinning
     OE's *own* default-config output (Hobijn et al. autolag, lags=9 for this
     series).  OE's default deliberately diverges from R's default (lags=4) by
     design (documented convention), so this is NOT a cross-tool test; it exists
     so a future refactor cannot silently change OE's default behavior.
"""

from __future__ import annotations

from pathlib import Path

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe

from ..r_runner import read_r

pytestmark = pytest.mark.r

# Tight tolerance for the statistic-only cross-tool anchors that genuinely agree
# to <=1e-15 (ADF, KPSS matched-bandwidth, ZA all match R urca to floating-point
# precision). See the v1.1.0 tolerance-standard re-audit.
RTOL_TIGHT = 1e-6

# Documented exception (rule 2 ceiling intentionally exceeded — see
# docs/timeseries-backend-recon.md, "PP-vs-R formula divergence"). R's ur.pp
# Z-tau statistic uses the *dependent-variable* (y_t) variance in the long-run
# correction term, whereas arch/Stata use the *regressor* (y_{t-1}) variance
# (textbook Hamilton). Both engines are internally self-consistent (OE==Stata to
# 8e-9; R==R's own formula to 1e-15); the two quantities differ by ~1.4e-5 (c) /
# ~5.9e-6 (ct), which is the genuine formula-level gap, not tolerable noise.
PP_R_RTOL = 2e-5

INPUT_CSV = (
    Path(__file__).resolve().parents[2]
    / "r" / "fixtures" / "inputs" / "ur_input.csv"
)

R_REF = {
    trend: {t: read_r(f"ur_{t}_{trend}") for t in ("adf", "pp", "kpss", "za")}
    for trend in ("c", "ct")
}

# OE's own default-config KPSS output, pinned for the self-consistency guard
# (Hobijn et al. autolag -> lags=9 on this 200-obs series).  See docstring.
OE_KPSS_C_DEFAULT = 0.3009308207544967
OE_KPSS_CT_DEFAULT = 0.21789596664515273


def _y() -> pd.Series:
    return pd.read_csv(INPUT_CSV)["y"].astype(float).reset_index(drop=True)


def _r_short_bandwidth(y: pd.Series) -> int:
    """Reproduce urca's ``lag="short"`` bandwidth: floor(4*(n/100)^0.25)."""
    n = len(y)
    return int(4 * (n / 100.0) ** 0.25)


_TRENDS = pytest.mark.parametrize("trend", ["c", "ct"])


@_TRENDS
def test_statistics_match_urca(trend):
    """Statistic equality vs R ``urca`` (cross-tool).

    * ADF vs ``ur.df``; Zivot-Andrews vs ``ur.za`` (R-only anchor: no Stata base
      command exists for ZA).
    * KPSS matched bandwidth: OE ``kpss(lags=4)`` vs ``ur.kpss(lag="short")``.
      This is NOT the default-config test -- it pins R's ``lag="short"``
      bandwidth and confirms OE reproduces the same statistic with it.
    * PP vs ``ur.pp(lag="short")``; OE mirrors that exact bandwidth via
      ``bandwidth="fixed"``.  DOCUMENTED EXCEPTION: R's ``ur.pp`` Z-tau uses the
      **dependent-variable** (y_t) variance in the long-run correction term,
      whereas arch (and Stata) use the **regressor** (y_{t-1}) variance -- the
      textbook Hamilton form.  The two differ by ~1.4e-5 (c) / ~5.9e-6 (ct); OE
      matches Stata to 8e-9, R matches its own formula to 1e-15.  This
      source-confirmed convention difference (docs/timeseries-backend-recon.md)
      is why PP uses ``PP_R_RTOL`` (2e-5), an evidenced exception to rule 2.
    """
    y = _y()
    ref = R_REF[trend]
    bw = _r_short_bandwidth(y)
    npt.assert_allclose(oe.adf(y, lags=0, trend=trend).stat, ref["adf"]["stat"],
                        rtol=RTOL_TIGHT)
    npt.assert_allclose(oe.kpss(y, trend=trend, lags=bw).stat, ref["kpss"]["stat"],
                        rtol=RTOL_TIGHT)
    npt.assert_allclose(oe.zivot_andrews(y, trend=trend, lags=0).stat,
                        ref["za"]["stat"], rtol=RTOL_TIGHT)
    npt.assert_allclose(oe.pp(y, trend=trend, bandwidth="fixed", lags=bw).stat,
                        ref["pp"]["stat"], rtol=PP_R_RTOL)


@pytest.mark.parametrize("trend, expected", [
    ("c", OE_KPSS_C_DEFAULT), ("ct", OE_KPSS_CT_DEFAULT),
])
def test_kpss_default_config(trend, expected):
    """Self-consistency guard for OE's *own* default KPSS configuration.

    OE's default uses the Hobijn et al. (1998) data-dependent bandwidth
    (lags=9 here), which deliberately differs from R's ``lag="short"`` default
    (lags=4).  This pins OE's default output so a refactor cannot change the
    default behavior silently.  It is a regression guard, not a cross-tool
    equality test.
    """
    oe_r = oe.kpss(_y(), trend=trend)
    assert oe_r.lags == 9
    npt.assert_allclose(oe_r.stat, expected, rtol=1e-9)


@pytest.mark.xfail(
    strict=True,
    reason="TS-1 (FUTURE_WORK line ~252): OE ADF CV = arch MacKinnon (2010);"
    " R urca CV = banded Fuller (1976). 5% quantile differs by ~3.8e-3 (c) /"
    " ~2.8e-3 (ct) >> 1e-6 until the Fuller-vintage table is ported.",
)
@_TRENDS
def test_adf_cv5_matches_urca(trend):
    """FUTURE_WORK TS-1: OE's printed ADF critical values do NOT match R
    ``urca``'s in small samples.

    OE surfaces arch's MacKinnon (2010) table (``cv_vintage`` label
    "MacKinnon (2010)"); R ``ur.df`` prints its banded Fuller (1976) quantiles.
    The statistic (asserted equal above) is the genuine cross-tool anchor, but
    the tabulated small-N quantiles diverge well above the 1e-6 parity ceiling.
    This strict xfail pins the REAL divergence at the 5% quantile so a future
    port of the Fuller/ERS vintage tables is caught as an xpass.
    """
    oe_r = oe.adf(_y(), lags=0, trend=trend)
    npt.assert_allclose(oe_r.critical_values["5%"], R_REF[trend]["adf"]["cv5"],
                        atol=1e-6)
