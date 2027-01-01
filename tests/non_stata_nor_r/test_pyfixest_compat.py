"""The pyfixest compat layer returns what pyfixest 0.60's private attributes held.

CI runs this on the oldest supported pyfixest (min-deps leg) and the newest,
so each helper is checked on both fitted-model layouts.
"""

import warnings

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from verimetrics._internal import pyfixest_compat as pfc

pf = pytest.importorskip("pyfixest")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 300
    d = pd.DataFrame({
        "id": rng.integers(0, 20, n),
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
    })
    d["y"] = rng.poisson(np.exp(0.3 * d["x1"]))
    d.loc[d["id"] == 5, "y"] = 0  # a fully separated group for fepois
    return d


def test_wald_f_matches_pyfixest_wald_test(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pf.feols("y ~ x1 + x2 | id", data=panel, vcov={"CRV1": "id"})
        ref = fit.wald_test()
    ref_f = float(ref["statistic"] if isinstance(ref, pd.Series) else ref.f_statistic)
    npt.assert_allclose(pfc.wald_f(fit), ref_f, rtol=1e-12)
    assert pfc.n_obs(fit) == len(panel)
    assert pfc.vcov(fit).shape == (2, 2)


def test_glm_pieces_are_the_weighted_sandwich(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pf.fepois("y ~ x1 + x2 | id", data=panel, vcov="hetero")
    X = pfc.glm_weighted_design(fit)
    # The bread is (X'WX)^-1, so it must invert the IRLS-weighted design.
    npt.assert_allclose(pfc.bread(fit), np.linalg.inv(X.T @ X), rtol=1e-8)
    dropped = pfc.dropped_positions(fit)
    separated = np.flatnonzero(panel["id"].to_numpy() == 5)
    npt.assert_array_equal(np.sort(dropped), separated)
    assert X.shape[0] == pfc.n_obs(fit) == len(panel) - len(separated)
    assert np.isfinite(pfc.loglik(fit)) and np.isfinite(pfc.deviance(fit))
