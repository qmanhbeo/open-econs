"""Non-parity checks for the OLS diagnostics battery.

bg_test, white_test, ljung_box, cooks_distance, leverage, the default (Stata/R)
dfbetas and diagnostics_table are pinned against Stata and R in
tests/stata/tests/test_stata_diagnostics.py and
tests/r/tests/test_r_diagnostics.py.  This file covers what those do not: the
``backend="statsmodels"`` branch of the dfbetas toggle (AGENTS.md rule 15) and
the shape/keys of the raw ``dfbeta()`` / ``influence()`` API.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence

import verimetrics as vm


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    n = 200
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    X = np.column_stack([np.ones(n), x1, x2])
    y = X @ np.array([1.0, 2.0, -1.5]) + rng.standard_normal(n)
    r = vm.ols("y ~ x1 + x2", data=pd.DataFrame({"y": y, "x1": x1, "x2": x2}))
    return r, sm.OLS(y, X).fit(), X.shape


def test_dfbetas_statsmodels_backend(fitted):
    """backend='statsmodels' reproduces statsmodels OLSInfluence.dfbetas."""
    r, sm_fit, _ = fitted
    got = r.dfbetas(backend="statsmodels").values
    assert got == pytest.approx(OLSInfluence(sm_fit).dfbetas, rel=1e-6)


def test_dfbeta_and_influence_api(fitted):
    r, _, shape = fitted
    raw = r.dfbeta()
    assert raw.shape == shape
    assert list(raw.columns) == list(r.coefficients.index)
    assert not raw.isna().any().any()

    inf = r.influence()
    assert set(inf) == {
        "cooks_distance", "leverage", "dfbetas", "resid_studentized", "dffits",
    }
    assert isinstance(inf["dfbetas"], pd.DataFrame)
    assert len(inf["dffits"]) == shape[0]
