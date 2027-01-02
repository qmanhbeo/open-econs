"""R parity for weights and HC0 with absorbed fixed effects (``fixest::feols``)."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.errors import SpecificationError

from ..r_runner import read_r

pytestmark = pytest.mark.r

R = read_r("fe_weights")
TOL = {"rtol": 0, "atol": 1e-6}
TWO_WAY = {"entity": "id", "time": "per"}
SE = [({"vcov": "iid"}, "se_iid"), ({"vcov": "HC1"}, "se_hc1"), ({"vcov": "HC0"}, "se_hc0"),
      ({}, "se_cluster")]


@pytest.fixture
def df(iv_formula_input: pd.DataFrame) -> pd.DataFrame:
    d = iv_formula_input.dropna().reset_index(drop=True)
    return d.assign(wt=np.exp(d["v"]), per=np.arange(len(d)) % 5 + 1)


@pytest.mark.parametrize(("kwargs", "se"), SE, ids=[s for _, s in SE])
def test_weighted_fe_matches_r(df, kwargs, se):
    r = vm.fe("y ~ x + w", df, weights="wt", **TWO_WAY, **kwargs)
    npt.assert_allclose(r.coefficients, R["fe"]["coef"], **TOL)
    npt.assert_allclose(r.std_errors, R["fe"][se], **TOL)
    npt.assert_allclose(r.residuals, R["fe"]["residuals"], **TOL)
    npt.assert_allclose(r.adj_r_squared, R["fe"]["adj_r2"], **TOL)
    one_way = vm.fe("y ~ x + w", df, weights="wt", entity="id", **kwargs)
    npt.assert_allclose(one_way.r_squared, R["fe_within_r2"], **TOL)


@pytest.mark.parametrize(("kwargs", "se"), SE, ids=[s for _, s in SE])
def test_weighted_fe_iv_matches_r(df, kwargs, se):
    extra = {"fe_robust": "hetero"} if kwargs.get("vcov") == "HC1" else {}
    r = vm.iv("y ~ w | x ~ z1 + z2", df, weights="wt", entity="id", **kwargs, **extra)
    order = ["x", "w"]  # fixest lists the instrumented regressor first
    npt.assert_allclose(r.coefficients[order], R["iv"]["coef"], **TOL)
    npt.assert_allclose(r.std_errors[order], R["iv"][se], **TOL)
    npt.assert_allclose(r.residuals, R["iv"]["residuals"], **TOL)
    npt.assert_allclose(r.cragg_donald_stat, R["iv"]["f"], rtol=1e-6)
    npt.assert_allclose(r.hansen_j_stat, R["iv"]["sargan"], **TOL)


def test_hc0_without_weights(df):
    """``fe`` used to fail with a pyfixest error, ``iv`` to return HC1."""
    npt.assert_allclose(vm.fe("y ~ x + w", df, vcov="HC0", **TWO_WAY).std_errors,
                        R["fe_plain_hc0"], **TOL)
    r = vm.iv("y ~ w | x ~ z1 + z2", df, vcov="HC0", entity="id")
    npt.assert_allclose(r.std_errors[["x", "w"]], R["iv_plain_hc0"], **TOL)


def test_weight_scale_zero_weights_and_limits(df):
    base = vm.fe("y ~ x + w", df, weights="wt", **TWO_WAY)
    scaled = vm.fe("y ~ x + w", df, weights=df["wt"].to_numpy() * 7, **TWO_WAY)
    pd.testing.assert_frame_equal(base.tidy(), scaled.tidy())
    assert base.rsd == pytest.approx(scaled.rsd)
    ones = vm.fe("y ~ x + w", df, weights=np.ones(len(df)), **TWO_WAY)
    plain = vm.fe("y ~ x + w", df, **TWO_WAY)
    npt.assert_allclose(ones.std_errors, plain.std_errors, rtol=1e-10)
    assert ones.r_squared == pytest.approx(plain.r_squared)
    part = df.assign(wt=df["wt"].where(df.index >= 20, 0.0))
    with pytest.warns(vm.RowsDroppedWarning, match="20 of"):
        dropped = vm.fe("y ~ x + w", part, weights="wt", **TWO_WAY)
    assert dropped.nobs == len(df) - 20
    with pytest.raises(SpecificationError, match="non-negative"):
        vm.fe("y ~ x + w", df, weights=-df["wt"], **TWO_WAY)
    with pytest.raises(NotImplementedError, match="HAC"):
        vm.fe("y ~ x + w", df, weights="wt", vcov="HAC", lags=1, **TWO_WAY)
