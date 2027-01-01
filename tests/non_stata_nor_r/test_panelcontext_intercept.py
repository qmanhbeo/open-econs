"""Regression tests for PanelContext intercept detection (``_ensure_intercept``).

The historical implementation matched the raw substring ``"1 +"`` against the
RHS of a formula. A regressor name ending in a digit before ``" + "`` -- e.g.
``"y ~ x1 + x2"`` contains the literal substring ``"1 +"`` (from ``x1 + x2``)
-- wrongly convinced the helper that an intercept was already present, so it
silently failed to add one. linearmodels' ``from_formula`` does *not* auto-add
an intercept on this path, so the dropped intercept shifted every other
coefficient. The fix tokenizes the RHS on ``+``/``-`` and matches ``1``/``0``
only as standalone terms (see ``panel_context.py``).
"""

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm


@pytest.fixture(scope="module")
def df_int() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n, t = 15, 10
    ids = np.repeat(np.arange(n), t)
    times = np.tile(np.arange(t), n)
    x1 = rng.standard_normal(n * t)
    x2 = rng.standard_normal(n * t)
    # Known intercept (1.5) so we can also check recovery, not just presence.
    e = rng.standard_normal(n * t) * (0.3 + 0.5 * np.sin(times))
    y = 1.5 + 0.8 * x1 - 1.2 * x2 + e
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "id": ids, "t": times,
                         "year2020": x1, "lag1": x2})


def test_intercept_added_for_digit_regressors(df_int):
    ctx = vm.PanelContext(df_int, entity="id", time="t")
    # Buggy behavior produced coefficients ['x1', 'x2'] with no intercept.
    r = ctx.driscoll_kraay("y ~ x1 + x2")
    assert list(r.coefficients.index) == ["Intercept", "x1", "x2"]
    # Adding the intercept explicitly must yield the same estimates.
    r_explicit = ctx.driscoll_kraay("y ~ 1 + x1 + x2")
    assert np.allclose(r.coefficients.values, r_explicit.coefficients.values, atol=1e-10)
    # And the known intercept is recovered (regressors are not mean-zero).
    assert abs(r.coefficients["Intercept"] - 1.5) < 0.2

    assert list(ctx.re("y ~ x1 + x2").coefficients.index) == ["Intercept", "x1", "x2"]
    # Names like year2020 / lag1 at the operator boundary must not fool the detector.
    assert list(ctx.driscoll_kraay("y ~ year2020 + lag1").coefficients.index) == [
        "Intercept", "year2020", "lag1"]


def test_explicit_intercept_terms_respected(df_int):
    ctx = vm.PanelContext(df_int, entity="id", time="t")
    cases = {
        # explicit / trailing "+ 1" (previously also mis-handled) must not double it
        "y ~ 1 + x1 + x2": ["Intercept", "x1", "x2"],
        "y ~ x1 + x2 + 1": ["Intercept", "x1", "x2"],
        # explicit suppression is preserved
        "y ~ 0 + x1 + x2": ["x1", "x2"],
        "y ~ x1 + x2 - 1": ["x1", "x2"],
        "y ~ x1 + x2 + 0": ["x1", "x2"],
    }
    for formula, expected in cases.items():
        names = [str(n) for n in ctx.driscoll_kraay(formula).coefficients.index]
        assert names == expected, formula
