"""Stata + R parity tests for the multinomial logit estimator (mlogit).

The baseline category is pinned explicitly on every backend (Stata
``baseoutcome(1)``, verimetrics ``base=1``, R ``factor(y, levels=1:3)``) because
Stata's default base is the *most frequent* category while statsmodels/R use the
*first (sorted)* category — they disagree by default.
"""

from __future__ import annotations

import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..stata_runner import INPUTS_DIR, read_stata
from ...r.r_runner import read_r

S = read_stata("mlogit_basic")
DF = pd.read_csv(INPUTS_DIR / "df_mlogit.csv")
TERMS = ["Intercept", "x1", "x2"]


def _suffix(v: str) -> str:
    return "cons" if v == "Intercept" else v


@pytest.fixture(scope="module")
def fit():
    return vm.mlogit("y ~ x1 + x2", data=DF, base=1)


@pytest.mark.stata
def test_coefficients_and_margins(fit):
    """N, coefficients for outcomes 2 and 3, and delta-method AMEs for all three
    outcomes (incl. the base) vs Stata (rtol 1e-6)."""
    assert fit.nobs == int(S["N"])
    for cat in [2, 3]:
        npt.assert_allclose(fit.coefficients.loc[cat, TERMS].values,
                            [S[f"b_{cat}_{_suffix(v)}"] for v in TERMS], rtol=1e-6)

    me = fit.margins()
    assert set(me.keys()) == {1, 2, 3}
    for cat in [1, 2, 3]:
        dfm = me[cat].set_index("term")
        npt.assert_allclose([dfm.loc["x1", "estimate"], dfm.loc["x2", "estimate"]],
                            [S[f"me_{cat}_x1"], S[f"me_{cat}_x2"]], rtol=1e-6, atol=1e-8)

    # baseline AME == -sum(non-baseline AMEs); AMEs sum to zero per regressor.
    base = me[fit.base_category].set_index("term")["estimate"]
    nonbase = sum(me[c].set_index("term")["estimate"] for c in fit.non_base_categories)
    resid = (base + nonbase).abs().max()
    assert resid < 1e-8, f"baseline AME identity residual too large: {resid}"


@pytest.mark.stata
@pytest.mark.parametrize(
    ("kwargs", "prefix"),
    [({}, "se_rob"), ({"cluster": "cluster"}, "se_clu")],
    ids=["robust", "cluster"],
)
def test_robust_and_cluster_se(kwargs, prefix):
    """Robust (HC1) and cluster SEs vs Stata ``mlogit, vce(robust)`` /
    ``vce(cluster)``.

    Stata scales the ML sandwich by N/(N-1) for robust and by G/(G-1) for
    cluster; statsmodels' own defaults (plain sandwich; G/(G-1)*(N-1)/(N-K))
    missed by ~1e-4 and this test used to allow 1e-3.  OE now applies Stata's
    factors (verimetrics.core.vcov.statsmodels_mle_cov), so the rule-2 1e-6
    tolerance holds.
    """
    r = vm.mlogit("y ~ x1 + x2", data=DF, base=1, **kwargs)
    diffs = [abs(r.std_errors.loc[cat, v] - S[f"{prefix}_{cat}_{_suffix(v)}"])
             for cat in [2, 3] for v in TERMS]
    maxd = max(diffs)
    assert maxd < 1e-6, f"{prefix} max diff {maxd}"


def test_predict_and_tidy(fit):
    """API smoke: predicted probabilities (one column per outcome, rows sum to 1)
    and tidy() lists every non-base outcome."""
    pr = fit.predict()
    assert pr.shape == (len(DF), 3)
    assert list(pr.columns) == ["1", "2", "3"]
    npt.assert_allclose(pr.sum(axis=1).to_numpy(), 1.0, rtol=1e-9)
    assert set(fit.tidy()["outcome"]) == {2, 3}


@pytest.mark.r
def test_r_coefficients(fit):
    """R nnet::multinom cross-check (coefficients only). CI-safe via the
    committed fixture produced by tests/r/generate-fixtures/mlogit.R (same
    input as the Stata df_mlogit.csv); no R binary and no skip required."""
    rdata = read_r("mlogit")
    maxd = 0.0
    for cat in [2, 3]:
        b = fit.coefficients.loc[cat]
        for v in TERMS:
            rv = "(Intercept)" if v == "Intercept" else v
            maxd = max(maxd, abs(b[v] - rdata["coef"][str(cat)][rv]))
    # R nnet uses a different optimizer; coefficients match to ~1e-4.
    assert maxd < 1e-3, f"R coefficient max diff {maxd}"
