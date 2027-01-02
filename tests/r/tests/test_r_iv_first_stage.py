"""R parity tests for ``iv``'s first-stage F and Cragg-Donald statistic.

Reference: AER's "Weak instruments" diagnostic, with sandwich covariances.  The
control ``w`` is a much stronger predictor than the instruments, so an F that
also tests the control is far too large and fails here.
"""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..r_runner import read_r

pytestmark = pytest.mark.r

R = read_r("iv_first_stage")

_MODELS = {
    "one_endog": "y ~ w | x1 ~ z1 + z2",
    "no_controls": "y ~ 1 | x1 ~ z1 + z2",
    "two_endog": "y ~ w | x1 + x2 ~ z1 + z2",
}
_COVS = {
    "iid": {"vcov": "iid"},
    "hc0": {"vcov": "HC0"},
    "hc1": {"vcov": "robust"},
    "hc2": {"vcov": "HC2"},
    "hc3": {"vcov": "HC3"},
    "cluster": {"cluster": "id"},
    "hac": {"vcov": "HAC", "lags": 2, "time": "time"},
    "hac_adjust": {"vcov": "HAC", "lags": 2, "time": "time", "hac_adjust": True},
}


@pytest.mark.parametrize("convention", ["stata", "r"])
@pytest.mark.parametrize("cov", _COVS)
@pytest.mark.parametrize("model", _MODELS)
def test_first_stage_matches_r(iv_first_stage_input: pd.DataFrame, model, cov, convention):
    r = vm.iv(_MODELS[model], iv_first_stage_input, convention=convention, **_COVS[cov])
    npt.assert_allclose(r.first_stage_f.values, R[model]["f"][cov], rtol=0, atol=1e-6)
    # Cragg-Donald assumes iid errors whatever `vcov` is.
    npt.assert_allclose(r.cragg_donald_stat, R[model]["cragg_donald"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("vcov", ["iid", "robust"])
def test_cragg_donald_with_fixed_effects_matches_r(iv_first_stage_input: pd.DataFrame, vcov):
    r = vm.iv(_MODELS["one_endog"], iv_first_stage_input, entity="id", vcov=vcov)
    npt.assert_allclose(r.cragg_donald_stat, R["entity_fe"]["cragg_donald"], rtol=0, atol=1e-6)
