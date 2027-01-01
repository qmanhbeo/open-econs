"""Property-based (hypothesis) tests for the v0.6 panel-data engine.

Fuzz random balanced panels and assert invariants that must hold for ANY panel:
- RE theta (the GLS weighting parameter) and rho lie in [0, 1]
- RE R-squared measures are finite; the correlation-based one lies in [0, 1]
- in-sample RE predictions reproduce fitted values
- the Hausman statistic is non-negative and its p-value is in [0, 1]

FE slopes are pinned against Stata (balanced) and linearmodels (unbalanced)
elsewhere, so they are not re-fuzzed here.
"""

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

import verimetrics as vm


def _random_panel(n_unit, n_time, seed):
    rng = np.random.default_rng(seed)
    n = n_unit * n_time
    entity = np.repeat(np.arange(n_unit), n_time)
    time = np.tile(np.arange(n_time), n_unit)
    alpha = rng.normal(0, 2, n_unit)
    beta_t = rng.normal(0, 1.5, n_time)
    x = rng.normal(0, 1, n)
    z = rng.normal(0, 1, n)
    y = 1.5 * x - 0.7 * z + alpha[entity] + beta_t[time] + rng.normal(0, 0.5, n)
    return pd.DataFrame({"y": y, "x": x, "z": z, "entity": entity, "time": time})


@settings(max_examples=15, deadline=None)
@given(
    n_unit=st.integers(5, 25),
    n_time=st.integers(3, 8),
    seed=st.integers(0, 1000),
)
def test_re_and_hausman_invariants(n_unit, n_time, seed):
    df = _random_panel(n_unit, n_time, seed)
    pc = vm.PanelContext(df, entity="entity", time="time")
    re = pc.re("y ~ x + z")

    assert isinstance(re.theta, float)
    assert 0.0 <= re.theta <= 1.0 + 1e-9
    assert 0.0 <= re.rho <= 1.0 + 1e-9

    # linearmodels' SS-based R² for RE/GLS can go negative (and above 1)
    # because GLS-transformed residuals may have larger SS than the raw
    # total SS around the grand mean.  This is inherent to the formula and
    # matches linearmodels' own output.  Stata does not report R² for RE.
    # We only require finiteness for the SS-based measures; the
    # correlation-squared alternative (r_squared_overall_corr) is always in [0,1].
    assert np.isfinite(re.r_squared_within)
    assert np.isfinite(re.r_squared_between)
    assert np.isfinite(re.r_squared_overall)
    assert 0.0 <= re.r_squared_overall_corr <= 1.0 + 1e-9

    assert np.allclose(re.predict().values, re.fitted_values.values, atol=1e-8)

    h = pc.hausman(pc.fe("y ~ x + z"), re)
    assert h.statistic >= 0.0
    assert 0.0 <= h.p_value <= 1.0
    assert h.df == 2
