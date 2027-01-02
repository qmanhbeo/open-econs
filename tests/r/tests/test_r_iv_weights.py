"""R parity for ``iv(weights=)``: ``AER::ivreg(weights = w)``."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.errors import SpecificationError

from ..r_runner import read_r

pytestmark = pytest.mark.r

R = read_r("iv_weights")
FORMULA = "y ~ w | x ~ z1 + z2"


@pytest.fixture
def df(iv_formula_input: pd.DataFrame) -> pd.DataFrame:
    d = iv_formula_input.dropna().reset_index(drop=True)
    return d.assign(wt=np.exp(d["v"]))


@pytest.mark.parametrize(("kwargs", "se", "f"), [
    ({"vcov": "iid"}, "se_iid", "first_stage_f_iid"),
    ({"vcov": "robust"}, "se_hc1", "first_stage_f_hc1"),
    ({"cluster": "id"}, "se_cluster", None),
], ids=["iid", "robust", "cluster"])
def test_weighted_iv_matches_r(df, kwargs, se, f):
    r = vm.iv(FORMULA, df, weights="wt", convention="r", **kwargs)
    assert r.nobs == R["nobs"]
    npt.assert_allclose(r.coefficients, R["coef"], rtol=0, atol=1e-6)
    npt.assert_allclose(r.std_errors, R[se], rtol=0, atol=1e-6)
    residuals = r.residuals() if callable(r.residuals) else r.residuals
    npt.assert_allclose(residuals, R["residuals"], rtol=0, atol=1e-6)
    npt.assert_allclose(r.cragg_donald_stat, R["first_stage_f_iid"], rtol=0, atol=1e-6)
    if f:
        npt.assert_allclose(r.first_stage_f["x"], R[f], rtol=0, atol=1e-6)


def test_weights_argument(df):
    by_name = vm.iv(FORMULA, df, weights="wt", vcov="iid")
    by_array = vm.iv(FORMULA, df, weights=df["wt"].to_numpy() * 7, vcov="iid")
    pd.testing.assert_frame_equal(by_name.tidy(), by_array.tidy())  # scale does not matter
    assert by_name.rsd == pytest.approx(by_array.rsd)

    part = df.assign(wt=df["wt"].where(df.index >= 20, 0.0))
    part.loc[30, "wt"] = np.nan
    with pytest.warns(vm.RowsDroppedWarning, match="21 of 397"):
        dropped = vm.iv(FORMULA, part, weights="wt", vcov="iid")
    used = part[part["wt"] > 0]
    pd.testing.assert_frame_equal(
        dropped.tidy(), vm.iv(FORMULA, used, weights="wt", vcov="iid").tidy())

    with pytest.raises(SpecificationError, match="non-negative"):
        vm.iv(FORMULA, df, weights=-df["wt"])
    with pytest.raises(SpecificationError, match="does not match data rows"):
        vm.iv(FORMULA, df, weights=[1, 2, 3])
    with pytest.raises(SpecificationError, match="not available with fixed effects"):
        vm.iv(FORMULA, df, weights="wt", entity="id")
