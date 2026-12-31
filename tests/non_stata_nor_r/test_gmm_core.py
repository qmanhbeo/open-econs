"""Cross-consistency test for the identity-weight (W=None) path of the shared GMM core.

The shared solver ``open_econs.models._gmm_core.estimate_gmm`` accepts a one-step
weighting matrix ``W``.  When ``W is None`` it defaults to the identity
(``W_inner = I``), giving ``A1 = (Z'Z)^{-1}`` -- the plain/iid GMM case.

Mathematical anchor: when a GMM system is *exactly identified* (number of
instrument columns ``L`` equals number of regressors ``p``) and weighted by the
identity, the GMM estimator is identical (in point estimates) to linear
2SLS/IV.  open-econs already ships a Stata-validated IV-2SLS estimator
(``oe.iv`` -> linearmodels), which is used here as the *independent* reference --
no fabricated numbers, no .dta fixtures.  (The public ``oe.gmm``/``oe.abond``
paths through this core are pinned against Stata/R in the parity suites; here we
check the core's own W=None and AB-convention switches directly.)

This file is TEST-ONLY.  It must not change any estimator logic.
"""

import numpy as np
import pandas as pd
import pytest

import open_econs as oe
from open_econs.models._gmm_core import estimate_gmm, _hac_S


def _scalar_hac_S(Z, e, eq_entity, max_lags, time_labels, adjust):
    """Independent scalar re-implementation of the original _hac_S loop.

    Used only to prove the vectorized version is bit-identical (rule 2).
    """
    L = Z.shape[1]
    n_tot = Z.shape[0]
    S = np.zeros((L, L))
    for ent in np.unique(eq_entity):
        mask = eq_entity == ent
        Z_e = Z[mask]
        e_e = e[mask]
        if time_labels is not None:
            order = np.argsort(time_labels[mask], kind="stable")
            Z_e = Z_e[order]
            e_e = e_e[order]
        moments = Z_e * e_e[:, None]
        T_ent = moments.shape[0]
        if T_ent == 0:
            continue
        S_ent = moments.T @ moments
        for lag in range(1, min(max_lags, T_ent - 1) + 1):
            w = 1.0 - lag / (max_lags + 1.0)
            Gamma = np.zeros((L, L))
            for t in range(lag, T_ent):
                Gamma += np.outer(moments[t], moments[t - lag])
            S_ent += w * (Gamma + Gamma.T)
        S += S_ent
    if adjust:
        S *= n_tot / max(float(n_tot - Z.shape[1]), 1.0)
    return S


@pytest.fixture
def exactly_identified_2sls():
    """Synthetic exactly-identified 2SLS setup: 1 endogenous + 1 instrument + intercept.

    Regressors X = [intercept, x]  (p = 2).
    Instruments Z = [intercept, z] (L = 2) -> L == p (exactly identified).
    """
    np.random.seed(20240711)
    n = 400
    z = np.random.normal(0, 1, n)
    x = 0.5 + 0.8 * z + np.random.normal(0, 0.5, n)
    y = 1.0 + 0.5 * x + np.random.normal(0, 1, n)
    df = pd.DataFrame({"y": y, "x": x, "z": z})

    Y = y.astype(float)
    X = np.column_stack([np.ones(n), x]).astype(float)  # [intercept, x]
    Z = np.column_stack([np.ones(n), z]).astype(float)  # [intercept, z]
    eq = np.arange(n)  # cross-sectional: each obs its own group
    return df, Y, X, Z, eq, n


class TestGmmCoreIdentityWeight:
    def test_identity_weight_is_2sls(self, exactly_identified_2sls):
        """W=None is exactly the identity-weighted case, and with the GENERIC
        defaults (sig2_scale=1.0, no small-sample correction) it reproduces
        textbook 2SLS: coefficients for every step/robust combination, and
        non-robust / robust SEs vs linearmodels (debiased=False)."""
        df, Y, X, Z, eq, n = exactly_identified_2sls
        out_default = estimate_gmm(Y, X, Z, eq, "one-step", False, None)
        out_identity = estimate_gmm(Y, X, Z, eq, "one-step", False, np.eye(n))
        assert np.allclose(out_default["b"], out_identity["b"], atol=1e-10)
        assert np.allclose(out_default["se"], out_identity["se"], atol=1e-10)

        iv_nr = oe.iv("y ~ 1 | x ~ z", data=df, cov_type="nonrobust")
        iv_r = oe.iv("y ~ 1 | x ~ z", data=df, cov_type="robust")
        assert np.allclose(out_default["se"], iv_nr.std_errors.values, rtol=1e-8, atol=1e-10)
        for step in ("one-step", "two-step"):
            for robust in (False, True):
                gmm = estimate_gmm(Y, X, Z, eq, step, robust, None)
                assert np.allclose(gmm["b"], iv_nr.coefficients.values, atol=1e-8)
                if robust:
                    assert np.allclose(gmm["se"], iv_r.std_errors.values,
                                       rtol=1e-8, atol=1e-10)

    def test_ab_params_reproduce_ab_convention(self, exactly_identified_2sls):
        """Passing the explicit AB values (sig2_scale=0.5,
        small_sample_correction=True) must reproduce the original AB convention
        gaps vs 2SLS -- proving the decoupling is faithful, not a silent change.

        non-robust one-step: factor (1/sqrt(2)) * sqrt(n/(n-k))
        robust (one/two-step): factor sqrt(n/(n-k))
        """
        df, Y, X, Z, eq, n = exactly_identified_2sls
        k = X.shape[1]
        nonrobust_factor = (1.0 / np.sqrt(2.0)) * np.sqrt(n / (n - k))
        robust_factor = np.sqrt(n / (n - k))
        iv_nr = oe.iv("y ~ 1 | x ~ z", data=df, cov_type="nonrobust")
        iv_r = oe.iv("y ~ 1 | x ~ z", data=df, cov_type="robust")
        gmm_nr = estimate_gmm(
            Y, X, Z, eq, "one-step", False, None,
            sig2_scale=0.5, small_sample_correction=True,
        )
        assert np.allclose(gmm_nr["se"], iv_nr.std_errors.values * nonrobust_factor,
                           rtol=1e-8, atol=1e-10)
        for step in ("one-step", "two-step"):
            gmm_r = estimate_gmm(
                Y, X, Z, eq, step, True, None,
                sig2_scale=0.5, small_sample_correction=True,
            )
            assert np.allclose(gmm_r["se"], iv_r.std_errors.values * robust_factor,
                               rtol=1e-8, atol=1e-10)


def _ragged_panel(rng, L):
    """Panel with ragged per-entity time lengths and a time index."""
    entities, tvals = [], []
    for ent in range(7):
        T = rng.integers(2, 12)
        entities += [ent] * T
        tvals += list(range(T))
    n = len(entities)
    return rng.standard_normal((n, L)), rng.standard_normal(n), np.array(entities), np.array(tvals)


def _hac_case(case):
    if case == "ragged_with_time":
        Z, e, eq, t = _ragged_panel(np.random.default_rng(1), 5)
        return Z, e, eq, t, False, (1, 2, 3, 4)
    if case == "adjust":
        rng = np.random.default_rng(42)
        Z, e = rng.standard_normal((200, 4)), rng.standard_normal(200)
        return Z, e, rng.integers(0, 9, 200), None, True, (1, 3)
    if case == "full_sample":
        # hac_weighting=True path: single entity, ordered by row.
        rng = np.random.default_rng(7)
        Z, e = rng.standard_normal((150, 6)), rng.standard_normal(150)
        return Z, e, np.zeros(150, dtype=int), None, False, (2, 5)
    # Default per-entity HAC with time_labels=None (cross-sectional-style).
    rng = np.random.default_rng(99)
    Z, e = rng.standard_normal((100, 3)), rng.standard_normal(100)
    return Z, e, rng.integers(0, 5, 100), None, False, (1, 2, 3)


@pytest.mark.parametrize("case", ["ragged_with_time", "adjust", "full_sample", "no_time_pooled"])
def test_hac_S_vectorized_bit_identical_to_scalar(case):
    """Bit-identical check that the vectorized `_hac_S` equals the scalar loop.

    Candidate D (2026-07-17): replaced the inner per-lag/per-t `np.outer`
    accumulation with a single batched `einsum` reduction.  The per-entity
    loop is preserved (ragged time dimensions).  Must reproduce the scalar
    loop EXACTLY (atol=0) because this matrix feeds abond/gmm VCE + J-stat
    to <=1e-6 vs Stata (rule 2).  If this ever drifts, keep the scalar
    version -- do not loosen tolerance.
    """
    Z, e, eq, time_labels, adjust, lag_grid = _hac_case(case)
    for max_lags in lag_grid:
        vec = _hac_S(Z, e, eq, max_lags, time_labels, adjust=adjust)
        ref = _scalar_hac_S(Z, e, eq, max_lags, time_labels, adjust=adjust)
        assert np.array_equal(vec, ref), (case, max_lags)
