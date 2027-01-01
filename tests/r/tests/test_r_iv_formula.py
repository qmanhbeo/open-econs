"""R parity tests for formula operators in ``iv`` and ``gmm``.

Up to 2.0.0 the formula was split on ``+ - * /`` and glued back with ``+``, so
several formulas silently fitted a different model (``I(w**2)`` became
``I(w + 2)``).  Reference: ``AER::ivreg``.
"""

from __future__ import annotations

import re

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.errors import SpecificationError

from ..r_runner import read_r

pytestmark = pytest.mark.r

R = read_r("iv_formula")

# name: (formula, labels in verimetrics' order, positions of those labels in R)
_W_X = (["Intercept", "w", "x"], [0, 1, 2])
CASES = {
    "no_constant": ("y ~ 0 + w | x ~ z1 + z2", ["w", "x"], [0, 1]),
    "interaction": ("y ~ w*v | x ~ z1 + z2", ["Intercept", "w", "v", "w:v", "x"], [0, 1, 2, 4, 3]),
    "square": ("y ~ w + I(w**2) | x ~ z1 + z2", ["Intercept", "w", "I(w ** 2)", "x"], [0, 1, 2, 3]),
    "removed_term": ("y ~ w + v - v | x ~ z1 + z2", *_W_X),
    "factor_control": ("y ~ C(g) + w | x ~ z1 + z2",
                       ["Intercept", "C(g)[T.b]", "C(g)[T.c]", "w", "x"], [0, 1, 2, 3, 4]),
    "log_outcome": ("np.log(py) ~ w | x ~ z1 + z2", *_W_X),
    "endog_square": ("y ~ w | x + I(x**2) ~ z1*z2", ["Intercept", "w", "x", "I(x ** 2)"], [0, 1, 2, 3]),
    "endog_factor": ("y ~ w | C(b) ~ z1 + z2", ["Intercept", "w", "C(b)[T.1]"], [0, 1, 2]),
    "instr_interaction": ("y ~ w | x ~ z1*z2", *_W_X),
    "instr_square": ("y ~ w | x ~ z1 + I(z1**2)", *_W_X),
    "fe_interaction": ("y ~ w*v | x ~ z1 + z2", ["w", "v", "w:v", "x"], [0, 1, 3, 2]),
    "fe_factor_control": ("y ~ C(g) + w | x ~ z1 + z2",
                          ["C(g)[T.b]", "C(g)[T.c]", "w", "x"], [1, 2, 3, 4]),
    "fe_log_outcome": ("np.log(py) ~ w | x ~ z1 + z2", ["w", "x"], [1, 2]),
    "fe_endog_factor": ("y ~ w | C(b) ~ z1 + z2", ["w", "C(b)[T.1]"], [1, 2]),
    "fe_instr_interaction": ("y ~ w | x ~ z1*z2", ["w", "x"], [1, 2]),
    "fe_instr_factor": ("y ~ w | x ~ C(g) + z1", ["w", "x"], [1, 2]),
}


@pytest.mark.filterwarnings("ignore::verimetrics.errors.RowsDroppedWarning")
@pytest.mark.parametrize("case", CASES)
def test_iv_formula_matches_r(iv_formula_input: pd.DataFrame, case):
    formula, labels, order = CASES[case]
    r = vm.iv(formula, iv_formula_input, vcov="iid", convention="r",
              entity="id" if case.startswith("fe_") else None)
    assert set(r.coefficients.index) == set(labels)
    assert set(r.first_stage_f.index) == {c for c in labels if re.search(r"\bx\b|\bb\b(?!\])", c)}
    npt.assert_allclose(r.coefficients[labels], np.take(R[case]["coef"], order), rtol=0, atol=1e-6)
    npt.assert_allclose(r.std_errors[labels], np.take(R[case]["se"], order), rtol=0, atol=1e-6)


@pytest.mark.filterwarnings("ignore::verimetrics.errors.RowsDroppedWarning")
def test_gmm_formula_equals_precomputed_columns(iv_formula_input: pd.DataFrame):
    d = iv_formula_input.assign(
        wv=lambda t: t.w * t.v, x_sq=lambda t: t.x**2, zz=lambda t: t.z1 * t.z2)
    a = vm.gmm("y ~ w*v | x + I(x**2) ~ z1*z2", d)
    b = vm.gmm("y ~ w + v + wv | x + x_sq ~ z1 + z2 + zz", d)
    npt.assert_allclose(a.coefficients.values, b.coefficients.values, rtol=1e-10)
    npt.assert_allclose(a.std_errors.values, b.std_errors.values, rtol=1e-10)
    assert list(vm.gmm("y ~ 0 + w | x ~ z1 + z2", d).coefficients.index) == ["w", "x"]


def test_regressor_in_both_blocks_is_endogenous(iv_formula_input: pd.DataFrame):
    d = iv_formula_input.dropna()
    both = vm.iv("y ~ w + x | x ~ z1 + z2", d).coefficients
    pd.testing.assert_series_equal(both, vm.iv("y ~ w | x ~ z1 + z2", d).coefficients)


def test_empty_endogenous_block_raises(iv_formula_input: pd.DataFrame):
    for formula in ("y ~ w | 1 ~ z1", "y ~ w | ~ z1", "y ~ w | x ~"):
        with pytest.raises(SpecificationError, match="endogenous regressor"):
            vm.iv(formula, iv_formula_input.dropna())
