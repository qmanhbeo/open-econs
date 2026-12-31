"""Stata parity tests for linear GMM (Stata `gmm` command, Stata/MP 17.0).

All 8 flavors (exactly-ID / over-ID x one-step / two-step x non-robust / robust)
verified against live Stata via read_stata().  See
tests/stata/generate-fixtures/gmm.do.

Convention notes (source-confirmed 2026-07-17):
  1. OE's gmm() includes the intercept as its own instrument in Z.
     Stata's `gmm` allows the user to specify moment conditions directly;
     our fixture matches OE's instrument set by using the single-equation
     form with ``instruments(z1 z2 z3 z4 z5)`` (Stata adds _cons
     automatically).  For exactly-identified models the estimates match
     OE to <=1e-7.
  2. For overidentified models, the fixture now uses Stata's
     ``instruments()`` + ``winitial(unadjusted)`` form, which gives the
     standard 2SLS one-step estimator.  Coefficients match OE to <=1e-7
     in all cases (one-step and two-step).
   3. Stata's ``gmm`` does NOT apply the Windmeijer (2005) finite-sample
      correction for two-step robust VCE, and it builds the robust MEAT of
      the two-step VCE's full sandwich from the TWO-step residuals e2 (the
      efficient-weight BREAD stays at the one-step residuals e1).  OE's
      default ``gmm()`` applies Windmeijer and builds the robust S from e1
      (the literature/R convention), so its two-step robust SEs diverge
      (~15%) from Stata's ``gmm``.  Setting ``windmeijer=False`` AND
      ``robust_meat="two-step"`` reproduces Stata's ``gmm`` two-step robust
      VCE exactly (<=1e-6; see GMM-WC in FUTURE_WORK.md).  The default
      (Windmeijer) path matches R's ``gmm`` package instead and is NOT a
      Stata-parity target.
  4. One-step J-statistic: Stata's ``e(J)`` uses the model-based
     weighting (from ``winitial(unadjusted)``) even when ``vce(robust)``
     is specified.  OE uses the robust S matrix when
     ``cov_type="robust"``.  Both values are valid under their
     respective conventions.  See GMM-J in FUTURE_WORK.md.
  5. Two-step J-statistic: matches OE to machine epsilon when coefficients
     match (both use efficient S^{-1} weighting).
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest

import open_econs as oe

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

# Read Stata results once at module level.
S = read_stata("gmm")

# Exactly-identified: Z = [intercept, z1, z2] (3 instruments = 3 params);
# expression form with winitial(identity) = 2SLS, matches OE to <=1e-7.
EID = "y ~ x1 + x2 | z1 + z2"
# Over-identified: Z = [intercept, z1..z5] (6 instruments, 3 params, 3 df);
# instruments()+winitial(unadjusted) = standard 2SLS one-step.
OID = "y ~ x1 + x2 | z1 + z2 + z3 + z4 + z5"


def _b(sfx):
    return [S[f"b{i}_{sfx}"] for i in range(3)]


def _se(sfx):
    return [S[f"se{i}_{sfx}"] for i in range(3)]


# (fixture suffix, formula, step, tol, assert SEs, J check).
# J check: "exact" = compare e(J); "positive" = one-step over-ID J is NOT
# compared (Stata uses model-based weighting from winitial(unadjusted) even with
# vce(robust); OE uses the robust S when cov_type="robust" -- both valid under
# their conventions, GMM-J in FUTURE_WORK), only dof and J > 0; None = no check.
# All fits use cov_type="robust" (the fixture's "_nr" and "_r" keys hold
# identical values).
FLAVORS = [
    ("eid_1s_nr", EID, "one-step", 1e-7, True, "exact"),
    ("eid_2s_nr", EID, "two-step", 1e-7, True, "exact"),
    ("eid_1s_r", EID, "one-step", 1e-7, True, None),
    ("eid_2s_r", EID, "two-step", 1e-7, True, None),
    ("oid_1s_nr", OID, "one-step", 1e-6, True, "positive"),
    # Two-step over-ID SEs not asserted on the default path: OE applies the
    # Windmeijer correction, Stata gmm does not (~15% gap, GMM-WC in FUTURE_WORK).
    ("oid_2s_nr", OID, "two-step", 1e-6, False, "exact"),
    ("oid_1s_r", OID, "one-step", 1e-6, True, "positive"),
]


@pytest.mark.parametrize(("sfx", "formula", "step", "tol", "check_se", "j_check"),
                         FLAVORS, ids=[f[0] for f in FLAVORS])
def test_gmm_default_path(df_gmm, sfx, formula, step, tol, check_se, j_check):
    r = oe.gmm(formula, df_gmm, step=step, cov_type="robust")
    npt.assert_allclose(r.coefficients.values, _b(sfx), atol=tol)
    if check_se:
        npt.assert_allclose(r.std_errors.values, _se(sfx), atol=tol)
    if j_check is None:
        return
    exactly_identified = formula == EID
    assert r.hansen_j_dof == (0 if exactly_identified else 3)
    if j_check == "exact":
        # Exactly-identified J is ~0; asserted at 1e-10 (two-step over-ID J
        # matches to machine eps when coefficients match: both use S^{-1}).
        npt.assert_allclose(r.hansen_j, S[f"J_{sfx}"], atol=1e-10 if exactly_identified else tol)
    else:
        assert r.hansen_j > 0


@pytest.mark.parametrize(
    ("sfx", "vce"),
    [
        ("oid_2s_r", {"cov_type": "robust"}),
        # Cluster: Stata builds BOTH the efficient weight (bread
        # A2 = S_cluster^{-1}) AND the VCE meat from the clustered moment
        # covariance, so the coefficient itself changes vs robust.
        ("oid_2s_cl", {"cov_type": "cluster", "cluster": "cluster"}),
        # HAC: bread and meat from the Newey-West (Bartlett) long-run
        # covariance; the HAC meat is the two-step-residual HAC S.
        ("oid_2s_hac", {"cov_type": "HAC", "lags": 3, "time": "t", "cluster": "cluster"}),
    ],
    ids=["robust", "cluster", "hac"],
)
def test_gmm_two_step_toggle_both_branches(df_gmm, sfx, vce):
    """Over-identified two-step robust/cluster/HAC: rule-15 toggle, both branches.

    Stata's ``gmm`` omits the Windmeijer correction and builds the robust MEAT
    from two-step residuals; ``windmeijer=False, robust_meat="two-step"``
    reproduces it to <=1e-6 (coefs, SEs, J).  The DEFAULT (Windmeijer,
    one-step meat) matches the literature / R's ``gmm`` package instead and is
    guarded against accidental regression to Stata parity.
    """
    oe_stata = oe.gmm(OID, df_gmm, step="two-step", windmeijer=False,
                      robust_meat="two-step", **vce)
    npt.assert_allclose(oe_stata.coefficients.values, _b(sfx), atol=1e-6)
    npt.assert_allclose(oe_stata.std_errors.values, _se(sfx), atol=1e-6)
    assert oe_stata.hansen_j_dof == 3
    npt.assert_allclose(oe_stata.hansen_j, S[f"J_{sfx}"], atol=1e-6)

    oe_default = oe.gmm(OID, df_gmm, step="two-step", **vce)
    gap = np.max(np.abs(oe_default.std_errors.values - np.array(_se(sfx))))
    assert gap > 1e-3, f"default gmm() unexpectedly matches Stata {sfx} SEs"
