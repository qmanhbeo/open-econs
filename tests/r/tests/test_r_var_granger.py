"""R parity tests for Granger / instantaneous causality.

Fixture
-------
``tests/r/fixtures/expected/var_basic.json`` stores F-test values from
R ``vars::causality(var_fit, cause="y1")``:

- ``granger_f_stat``, ``granger_f_pvalue``, ``granger_f_df1``, ``granger_f_df2``
- ``instant_chi2``, ``instant_pvalue``, ``instant_df``

``vec2var()`` is smoke-tested alongside ``vecm_fit`` in ``test_r_vecm.py``.
"""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as oe

from ..r_runner import read_r

pytestmark = pytest.mark.r

# Module-level fixture cache
R_VAR = read_r("var_basic")
DF_VAR_INPUT = pd.read_csv("tests/r/fixtures/inputs/var_input.csv")

RTOL = 1e-4


@pytest.fixture(scope="module")
def var_result():
    return oe.var_fit(DF_VAR_INPUT, lags=2, trend="c")


def test_granger_f_and_wald(var_result):
    """F-test (OE default) vs R ``vars::causality``; Wald variant cross-check.

    Stata ``vargranger`` default is Wald (chi-squared).  OE's Wald variant is
    cross-checked for internal consistency: ``Wald = df1 * F`` (exact for
    linear restrictions); the p-values are close for large df2.
    """
    gc_f = oe.granger_causality(var_result, caused="y2", causing="y1", kind="f")
    npt.assert_allclose([gc_f.test_statistic, gc_f.pvalue],
                        [R_VAR["granger_f_stat"], R_VAR["granger_f_pvalue"]], rtol=RTOL)
    df1 = R_VAR["granger_f_df1"]
    assert gc_f.df[0] == df1
    assert gc_f.df[1] == R_VAR["granger_f_df2"]

    gc_wald = oe.granger_causality(var_result, caused="y2", causing="y1", kind="wald")
    npt.assert_allclose(gc_wald.test_statistic, df1 * gc_f.test_statistic, rtol=1e-10)
    assert gc_wald.df == df1
    npt.assert_allclose(gc_wald.pvalue, gc_f.pvalue, rtol=0.01)


def test_instantaneous_causality(var_result):
    inst = oe.instantaneous_causality(var_result, causing="y1")
    npt.assert_allclose([inst.test_statistic, inst.pvalue],
                        [R_VAR["instant_chi2"], R_VAR["instant_pvalue"]], rtol=RTOL)
    assert inst.df == R_VAR["instant_df"]
