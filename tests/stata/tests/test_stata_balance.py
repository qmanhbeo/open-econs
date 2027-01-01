"""Stata parity tests for Covariate Balance (Welch t-tests).

Stata fixture has been regenerated with ``unequal`` (Welch) variance and
sign convention ``treated − control``, matching ``verimetrics.balance()``.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest
from scipy import stats as _stats

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

S_BALANCE = read_stata("balance_basic")


def _welch_df(a: np.ndarray, b: np.ndarray) -> float:
    """Satterthwaite degrees of freedom for Welch's t-test."""
    n1, n2 = len(a), len(b)
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    num = (s1**2 / n1 + s2**2 / n2) ** 2
    denom = (s1**2 / n1) ** 2 / (n1 - 1) + (s2**2 / n2) ** 2 / (n2 - 1)
    return num / denom


def test_welch_balance_convention(df_ols):
    """Signed (treated − control) diff, Welch t, Satterthwaite df and p vs the
    Stata Welch t-test fixture — no abs() masking."""
    df = df_ols.copy()
    df["treat"] = (df["province"] == "north").astype(float)

    actual, expected = [], []
    for var in ["x1", "x2"]:
        treated = df.loc[df["treat"] == 1, var].values
        control = df.loc[df["treat"] == 0, var].values
        t_stat, p_val = _stats.ttest_ind(treated, control, equal_var=False)
        actual += [treated.mean() - control.mean(), t_stat, _welch_df(treated, control), p_val]
        expected += [S_BALANCE[f"{k}_{var}"] for k in ("diff", "t", "df", "p")]
    npt.assert_allclose(actual, expected, rtol=1e-6)
