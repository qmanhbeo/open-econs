"""Data read from Stata files keep small integer types; formulas must not overflow."""

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics._internal.formula import prepare_data


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(0)
    n = 400
    age = rng.integers(18, 80, n)
    wide = pd.DataFrame({
        "age": age, "z": age + rng.integers(0, 9, n), "firm": np.arange(n) % 40,
        "year": np.arange(n) // 40, "d": rng.integers(0, 2, n), "income": rng.integers(0, 90_000, n)})
    wide["y"] = 0.05 * age - 0.0005 * age**2 + rng.normal(size=n)
    wide["b"] = (wide["y"] > wide["y"].median()).astype(int)
    small = wide.astype({"age": "int8", "z": "int8", "firm": "int8", "year": "int8", "d": "int8",
                         "income": "int32", "b": "int8"})
    return wide, small


FITS = {
    "ols": lambda d: vm.ols("y ~ age + I(age**2)", d),
    "ols_int32": lambda d: vm.ols("y ~ I(income**2)", d),
    "fe": lambda d: vm.fe("y ~ age + I(age**2)", d, entity="firm"),
    "iv": lambda d: vm.iv("y ~ 1 | age ~ z + I(z**2)", d),
    "gmm": lambda d: vm.gmm("y ~ 1 | age ~ z + I(z**2)", d),
    "logit": lambda d: vm.logit("b ~ age + I(age**2)", d),
    "probit": lambda d: vm.probit("b ~ age + I(age**2)", d),
    "quantile_reg": lambda d: vm.quantile_reg("y ~ age + I(age**2)", d),
    "robust_reg": lambda d: vm.robust_reg("y ~ age + I(age**2)", d),
    "tobit": lambda d: vm.tobit("y ~ age + I(age**2)", d, left=0),
    "abond": lambda d: vm.abond("y ~ I(age**2)", d, entity="firm", time="year"),
    "psm": lambda d: vm.psm(d, outcome="y", formula="d ~ age + I(age**2)"),
}


@pytest.mark.parametrize("name", FITS)
def test_squares_do_not_overflow(frames, name):
    wide, small = (FITS[name](d).tidy() for d in frames)
    np.testing.assert_allclose(small["estimate"], wide["estimate"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(small["std_error"], wide["std_error"], rtol=1e-8, atol=1e-10)


def test_types_are_widened_and_the_input_is_left_alone():
    d = pd.DataFrame({"a": np.int8([1]), "u": np.uint16([1]), "f": np.float32([1]), "b": [True],
                      "s": ["x"], "i": pd.array([1], "Int16")})
    out = prepare_data(d)
    assert [str(t) for t in out.dtypes.drop("s")] == ["int64", "int64", "float64", "bool", "Int64"]
    assert str(d["a"].dtype) == "int8"
