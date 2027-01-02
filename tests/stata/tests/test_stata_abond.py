"""Stata parity tests for Arellano-Bond GMM (xtabond2 3.7.2).

All 8 flavors (collapsed / non-collapsed × one-step / two-step × non-robust / robust)
verified against live Stata via read_stata().  See tests/stata/generate-fixtures/abond.do.
"""

from __future__ import annotations

import numpy.testing as npt
import pytest

import verimetrics as vm

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

RTOL = 1e-6

# Read Stata results once at module level.
S = read_stata("abond")
# System GMM (Blundell-Bond) fixture: tests/stata/generate-fixtures/sysgmm.do.
S_SYS = read_stata("sysgmm")

# (fixture suffix, collapse, step, robust).  Two-step robust = Windmeijer-corrected.
DIFF_FLAVORS = [
    ("c_1s_nr", True, "one-step", False),
    ("c_2s_nr", True, "two-step", False),
    ("c_1s_r", True, "one-step", True),
    ("c_2s_r", True, "two-step", True),
    ("nc_1s_nr", False, "one-step", False),
    ("nc_2s_nr", False, "two-step", False),
    ("nc_1s_r", False, "one-step", True),
    ("nc_2s_r", False, "two-step", True),
]
# System GMM: one/two-step x non-robust/robust, all collapsed.
SYS_FLAVORS = [f for f in DIFF_FLAVORS if f[1]]


def _fit(df_panel, collapse, step, robust, system=False):
    # The fixture's gmm(L.y, lag(2 4)) is y from t-3 to t-5.
    extra = {"gmm_lags": {"y": (3, 5)}}
    if system:  # gmm(L.y, lag(2 4)) and gmm(L.y, lag(1 1)), both in both equations
        extra = {"system": True, "gmm_lags": {"y": [(3, 5), (2, 2)]}}
    return vm.abond("y ~ x + z", data=df_panel, entity="entity", time="time",
                    step=step, lags=1, exogenous=["x", "z"], collapse=collapse,
                    vcov="robust" if robust else "iid", **extra)


@pytest.mark.parametrize(("sfx", "collapse", "step", "robust"), DIFF_FLAVORS,
                         ids=[f[0] for f in DIFF_FLAVORS])
def test_difference_gmm(df_panel, sfx, collapse, step, robust):
    """Difference GMM: N / #instruments / #groups, coefs, SEs, AR(1), AR(2)."""
    r = _fit(df_panel, collapse, step, robust)
    assert r.n_obs == int(S[f"N_{sfx}"])
    assert r.n_instruments == int(S[f"j_{sfx}"])
    assert r.n_entities == int(S[f"N_g_{sfx}"])
    npt.assert_allclose(
        [*r.coefficients.values, *r.std_errors.values, r.ar1_stat, r.ar2_stat],
        [*(S[f"b_{v}_{sfx}"] for v in ("Ly", "x", "z")),
         *(S[f"se_{v}_{sfx}"] for v in ("Ly", "x", "z")),
         S[f"ar1_{sfx}"], S[f"ar2_{sfx}"]],
        rtol=RTOL,
    )


@pytest.mark.parametrize(("sfx", "collapse", "step", "robust"), SYS_FLAVORS,
                         ids=[f[0] for f in SYS_FLAVORS])
def test_system_gmm(df_panel, sfx, collapse, step, robust):
    """System GMM (Blundell-Bond): every number the fixture holds."""
    r = _fit(df_panel, collapse, step, robust, system=True)
    assert r.n_obs == int(S_SYS[f"N_{sfx}"])
    assert r.n_entities == int(S_SYS[f"N_g_{sfx}"])
    assert r.n_instruments == int(S_SYS[f"zrank_{sfx}"]) - 1  # one is always zero
    npt.assert_allclose(
        [*r.coefficients.values, *r.std_errors.values, r.sig2, r.ar1_stat, r.ar2_stat],
        [*(S_SYS[f"b_{v}_{sfx}"] for v in ("Ly", "x", "z", "cons")),
         *(S_SYS[f"se_{v}_{sfx}"] for v in ("Ly", "x", "z", "cons")),
         S_SYS[f"sig2_{sfx}"], S_SYS[f"ar1_{sfx}"], S_SYS[f"ar2_{sfx}"]],
        rtol=RTOL,
    )
    if sfx == "c_1s_nr":  # xtabond2 reports only the Sargan test here
        npt.assert_allclose(r.hansen_j_pvalue, S_SYS[f"sargan_p_{sfx}"], rtol=RTOL)
    else:  # one of the 11 instruments is always zero: 10 - 4 degrees of freedom
        assert r.hansen_j_dof == 6
        npt.assert_allclose(
            [r.hansen_j, r.hansen_j_pvalue],
            [S_SYS[f"hansen_j_{sfx}"], S_SYS[f"hansen_p_{sfx}"]], rtol=RTOL,
        )
