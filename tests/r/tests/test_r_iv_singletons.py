"""R parity: fixed-effects ``iv`` keeps entities observed once.

Reference: ``fixest::feols(fixef.rm = "none")``.

Three singletons sit in the middle of the data, so dropping them shifts the
residuals of every later row.
"""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..r_runner import R_INPUTS_DIR, read_r

pytestmark = pytest.mark.r

R = read_r("iv_singletons")


@pytest.mark.parametrize(("kwargs", "se"), [
    ({"vcov": "iid"}, "se_iid"),
    ({"vcov": "robust", "fe_robust": "hetero"}, "se_hetero"),
    ({"vcov": "robust"}, "se_cluster"),  # Stata xtivreg: robust = clustered by entity
    ({"cluster": "id"}, "se_cluster"),
], ids=["iid", "hetero", "xtivreg-robust", "cluster"])
def test_singletons_are_kept(kwargs, se):
    df = pd.read_csv(R_INPUTS_DIR / "iv_singletons_input.csv")
    df.index = df.index + 1000  # labels, not positions
    r = vm.iv("y ~ w | x ~ z1 + z2", df, entity="id", **kwargs)
    assert r.nobs == R["nobs"] == len(df)
    assert r.df_resid == len(df) - df["id"].nunique() - 2
    npt.assert_allclose(r.coefficients[["w", "x"]], R["coef"], rtol=0, atol=1e-6)
    npt.assert_allclose(r.std_errors[["w", "x"]], R[se], rtol=0, atol=1e-6)
    npt.assert_allclose(r.cragg_donald_stat, R["first_stage_f"], rtol=0, atol=1e-6)
    residuals = r.residuals() if callable(r.residuals) else r.residuals
    assert residuals.index.equals(df.index)
    npt.assert_allclose(residuals, R["residuals"], rtol=0, atol=1e-6)
    # Sargan assumes iid errors, so it does not change with `vcov`.
    npt.assert_allclose([r.hansen_j_stat, r.hansen_j_p_value], R["sargan"], rtol=0, atol=1e-6)


def test_overid_test_with_two_way_fixed_effects():
    df = pd.read_csv(R_INPUTS_DIR / "iv_singletons_input.csv")
    r = vm.iv("y ~ w | x ~ z1 + z2", df, entity="id", time_fe="t", vcov="iid")
    npt.assert_allclose([r.hansen_j_stat, r.hansen_j_p_value], R["sargan_twoway"], rtol=0, atol=1e-6)


def test_absorbed_instrument_is_not_a_restriction():
    """``z2`` constant within entity leaves the model exactly identified."""
    df = pd.read_csv(R_INPUTS_DIR / "iv_singletons_input.csv")
    df["z2"] = df.groupby("id")["z2"].transform("mean")
    r = vm.iv("y ~ w | x ~ z1 + z2", df, entity="id", vcov="iid")
    assert (r.hansen_j_stat, r.hansen_j_p_value) == (0.0, 1.0)
