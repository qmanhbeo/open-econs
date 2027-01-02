import numpy as np
import pandas as pd
import pytest

import verimetrics as vm


def _sim_rdd(tau=3.0, n=2000, cutoff=0.0, seed=0, fuzzy=False):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, size=n)
    eps = rng.normal(0, 1, size=n)
    if fuzzy:
        # Treatment jumps at the cutoff but with imperfect compliance.
        # Treatment probability: 0.2 below cutoff, 0.8 above (jump of 0.6).
        p = 0.2 + 0.6 * (x >= cutoff).astype(float)
        treat = (rng.uniform(size=n) < p).astype(float)
    else:
        treat = (x >= cutoff).astype(float)
    y = 1.0 * x + tau * treat + eps
    return pd.DataFrame({"y": y, "x": x, "treat": treat})


def test_rdd_sharp_recovers_discontinuity():
    df = _sim_rdd(tau=3.0, seed=0)
    r = vm.rdd(df, outcome="y", running="x", cutoff=0.0, bandwidth_select="ik",
               vcov="HC0")
    assert np.isclose(r.effect, 3.0, atol=0.5)
    assert r.p_value < 0.05
    assert r.n_left > 0 and r.n_right > 0
    assert r.fuzzy is False


def test_rdd_fuzzy_recovers_discontinuity():
    df = _sim_rdd(tau=3.0, fuzzy=True, seed=1)
    r = vm.rdd(df, outcome="y", running="x", cutoff=0.0, treatment="treat",
               fuzzy=True, bandwidth_select="ik", vcov="HC0")
    assert np.isclose(r.effect, 3.0, atol=0.5)
    assert r.fuzzy is True


def test_rdd_bandwidth_reduces_sample():
    df = _sim_rdd(tau=3.0, seed=2)
    r_wide = vm.rdd(df, outcome="y", running="x", cutoff=0.0, bandwidth=1.5)
    r_narrow = vm.rdd(df, outcome="y", running="x", cutoff=0.0, bandwidth=0.4)
    assert r_narrow.n_left + r_narrow.n_right < r_wide.n_left + r_wide.n_right
    assert np.isclose(r_narrow.effect, 3.0, atol=0.3)


def test_rdd_invalid_args():
    df = _sim_rdd(seed=0)
    with pytest.raises(ValueError):
        vm.rdd(df, outcome="y", running="x", cutoff=0.0, fuzzy=True)  # fuzzy needs treatment
    with pytest.raises(ValueError):
        vm.rdd(df, outcome="y", running="x", cutoff=0.0, kernel="epanechnikov")


@pytest.mark.parametrize("select", ["ik", "cct"])
@pytest.mark.parametrize("fuzzy", [False, True])
def test_rdd_drops_rows_with_missing_values(select, fuzzy):
    """Rows missing the outcome, running variable or treatment are dropped.

    rdrobust drops them; the built-in path used to keep them, so one missing
    outcome near the cutoff turned the estimate into NaN.
    """
    df = _sim_rdd(seed=3, fuzzy=fuzzy)
    holed = df.copy()
    holed.loc[[4, 9, 15], "y"] = np.nan
    holed.loc[[20, 21], "x"] = np.nan
    holed.loc[[30], "treat"] = np.nan
    keep = holed.dropna().index if fuzzy else holed[["y", "x"]].dropna().index
    kw = dict(outcome="y", running="x", cutoff=0.0, bandwidth_select=select,
              treatment="treat" if fuzzy else None, fuzzy=fuzzy)
    with pytest.warns(vm.RowsDroppedWarning, match=f"Dropped {len(df) - len(keep)} of"):
        got = vm.rdd(holed, **kw)
    want = vm.rdd(df.loc[keep], **kw)
    assert np.isfinite(got.effect)
    assert got.effect == pytest.approx(want.effect, abs=1e-12)
    assert got.se == pytest.approx(want.se, abs=1e-12)
    assert got.bandwidth == pytest.approx(want.bandwidth, abs=1e-12)
    assert (got.n_left, got.n_right) == (want.n_left, want.n_right)
