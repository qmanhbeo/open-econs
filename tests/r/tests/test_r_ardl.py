"""R parity tests for ARDL/UECM + PSS(2001) bounds test.

Fixture
-------
``tests/r/fixtures/expected/ardl.json`` stores the ground truth from R's
``ARDL`` package (v0.2.5) for the canonical ``denmark`` example:

    LRM ~ LRY + IBO + IDE, order = c(3, 1, 3, 2), PSS case 3.

It contains:

- ``f_stat`` / ``t_stat``  -- bounds F / t statistics
- ``ec_term``              -- coef on the lagged level of LRM (L(LRM, 1))
- ``lr_LRY`` / ``lr_IBO`` / ``lr_IDE`` -- long-run multipliers
- ``f_cv_lower_*`` / ``f_cv_upper_*`` -- PSS(2001) Table CI F I(0)/I(1)
- ``t_cv_lower_*`` / ``t_cv_upper_*`` -- PSS(2001) Table CII t I(0)/I(1)

Per the parity standard, p-values are NEVER asserted cross-tool.  Only the
statistics, the EC term, the long-run multipliers, and the PSS(2001)
critical values are compared to 1e-6.
"""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..r_runner import read_r

pytestmark = pytest.mark.r

# Module-level fixture cache
R = read_r("ardl")
DF = pd.read_csv("tests/r/fixtures/inputs/ardl_input.csv")

ATOL = 1e-6


def test_bounds_and_long_run_match_r():
    """OE uecm_fit + bounds_test vs R ARDL package, PSS case 3, k=3."""
    uecm_result = vm.uecm_fit(
        DF,
        outcome="LRM",
        exog=["LRY", "IBO", "IDE"],
        order={"LRY": 1, "IBO": 3, "IDE": 2},
        lags=3,
        trend="c",
    )
    bounds = uecm_result.bounds_test(3, cv_vintage="pss2001")
    got, want = [], []
    got += [bounds.f_stat, bounds.t_stat, uecm_result.ec_term]
    want += [R["f_stat"], R["t_stat"], R["ec_term"]]
    for v in ("LRY", "IBO", "IDE"):
        got.append(uecm_result.long_run[v])
        want.append(R[f"lr_{v}"])
    for stat in ("f", "t"):
        for side in ("lower", "upper"):
            crit = getattr(bounds, f"{stat}_crit_{side}")
            for lvl in ("10", "5", "1"):
                got.append(crit[f"{lvl}%"])
                want.append(R[f"{stat}_cv_{side}_{lvl}"])
    npt.assert_allclose(got, want, rtol=0, atol=ATOL)
