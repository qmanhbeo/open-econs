"""Unit tests for the McCrary / Cattaneo-Jansson-Ma density (manipulation) test.

These do not require Stata (numerical parity of both backends is pinned in
tests/stata/tests/test_stata_rdd_density.py).  They check the *behavior* of the
test: it must reject a deliberately manipulated running variable, fail to
reject a smooth one, and degrade gracefully on degenerate inputs.
"""

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.models.causal.rdd import _RDENSITY, DensityTestResult


def _manipulated(seed: int = 123) -> pd.DataFrame:
    """Running variable with a clear pile-up just above the cutoff (cutoff 0)."""
    rng = np.random.default_rng(seed)
    x_below = rng.uniform(-1.0, 0.0, 1500)
    x_pile = rng.uniform(0.0, 0.04, 600)       # extra mass right at the cutoff
    x_above = rng.uniform(0.15, 1.0, 900)      # gap then continuous tail
    x = np.concatenate([x_below, x_pile, x_above])
    return pd.DataFrame({"x": x, "y": x})


def _smooth(seed: int = 5) -> pd.DataFrame:
    """Smooth (uniform) running variable - no manipulation."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, 3000)
    return pd.DataFrame({"x": x, "y": x})


@pytest.mark.parametrize("backend", ["rddensity", "builtin"])
def test_density_rejects_manipulation_not_smooth(backend):
    if backend == "rddensity" and not _RDENSITY:
        pytest.skip("rddensity not installed")
    r = vm.density_test(_manipulated(), running="x", cutoff=0.0, backend=backend)
    # Unambiguous rejection (p well below 0.01 - robust to numerical noise).
    assert r.p_value < 0.01
    # Density is higher just above the cutoff (positive theta).
    assert r.theta > 0
    assert r.fhat_right > r.fhat_left
    assert isinstance(r, DensityTestResult)

    assert vm.density_test(_smooth(), running="x", cutoff=0.0, backend=backend).p_value > 0.05


def test_density_auto_backend_and_rdresult_delegation():
    df = _smooth()
    r = vm.density_test(df, running="x", cutoff=0.0, backend="auto")
    assert r.backend == ("rddensity" if _RDENSITY else "builtin")
    if _RDENSITY:
        # The two backends agree (data-driven bandwidth path, not pinned by parity).
        builtin = vm.density_test(df, running="x", cutoff=0.0, backend="builtin")
        assert abs(r.theta - builtin.theta) < 1e-6

    rd = vm.rdd(df, outcome="y", running="x", cutoff=0.0, bandwidth_select="ik", vcov="HC0")
    r = rd.density_test(df, backend="builtin")
    assert isinstance(r, DensityTestResult)
    assert r.n_left + r.n_right == len(df)


def test_density_degenerate_inputs_do_not_crash():
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.5, 0.5, 12)
    r = vm.density_test(pd.DataFrame({"x": x, "y": x}), running="x", cutoff=0.0, backend="builtin")
    assert isinstance(r, DensityTestResult)

    # All observations on one side of the cutoff -> the other side is empty.
    rng = np.random.default_rng(1)
    x = rng.uniform(0.1, 1.0, 500)
    r = vm.density_test(pd.DataFrame({"x": x, "y": x}), running="x", cutoff=0.0, backend="builtin")
    assert np.isnan(r.theta) or r.n_left == 0
    assert isinstance(r, DensityTestResult)


def test_density_builtin_drops_missing_running_values():
    """A missing running value is dropped, as rddensity does, not counted right."""
    df = _smooth()
    holed = df.copy()
    holed.loc[[3, 50, 700], "x"] = np.nan
    with pytest.warns(vm.RowsDroppedWarning, match="Dropped 3 of 3000"):
        got = vm.density_test(holed, running="x", cutoff=0.0, backend="builtin")
    want = vm.density_test(holed.dropna(), running="x", cutoff=0.0, backend="builtin")
    g, w = got.tidy().iloc[0], want.tidy().iloc[0]
    for col in ("estimate", "std_error", "h_left", "h_right", "n_left", "n_right"):
        assert g[col] == pytest.approx(w[col], abs=1e-12), col
