"""R parity tests for VAR lag-order selection (``var_select_order``).

IC convention
-------------
OE's default ``var_select_order()`` uses the standard IC convention (all
parameters in the penalty), matching R ``VARselect`` and statsmodels.

Fixture
-------
``tests/r/fixtures/expected/var_basic.json`` stores ``selected_lag``
from R ``VARselect(y, lag.max=5, type="const")``.
"""

from __future__ import annotations

import pandas as pd
import pytest

import verimetrics as oe

from ..r_runner import read_r

pytestmark = pytest.mark.r

# Module-level fixture cache
R_VAR = read_r("var_basic")
DF_VAR_INPUT = pd.read_csv("tests/r/fixtures/inputs/var_input.csv")


def test_selected_lags_match_varselect():
    """OE standard IC selected lags vs R ``VARselect``."""
    res = oe.var_select_order(DF_VAR_INPUT, maxlags=5, trend="c")
    for ic in ("aic", "bic", "hqic", "fpe"):
        assert res.selected[ic] == R_VAR["selected_lag"][ic], ic
