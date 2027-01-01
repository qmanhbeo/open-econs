"""Stata parity tests for Logit and Probit."""

from __future__ import annotations

import numpy.testing as npt
import pytest

import verimetrics as vm

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

S_BASIC = {"logit": read_stata("logit_basic"), "probit": read_stata("probit_basic")}
S_MARGINS = {"logit": read_stata("logit_margins"), "probit": read_stata("probit_margins")}
KEYS = ["int", "x1", "x2"]


@pytest.mark.parametrize("model", ["logit", "probit"])
def test_binary_choice_parity(df_logit, model):
    """Coefficients, SEs, N and average marginal effects (one fit)."""
    s = S_BASIC[model]
    r = getattr(vm, model)("y ~ x1 + x2", data=df_logit, vcov="iid")
    npt.assert_allclose(r.coefficients.values, [s[f"b_{k}"] for k in KEYS], rtol=1e-6)
    npt.assert_allclose(r.std_errors.values, [s[f"se_{k}"] for k in KEYS], rtol=1e-6)
    assert r.nobs == int(s["N"])
    npt.assert_allclose(r.margins()["estimate"].values,
                        [S_MARGINS[model]["me_x1"], S_MARGINS[model]["me_x2"]], rtol=1e-6)
