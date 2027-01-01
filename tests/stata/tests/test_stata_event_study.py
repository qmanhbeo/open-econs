"""Stata parity tests for event-study regression."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

from ..stata_runner import read_stata

pytestmark = pytest.mark.stata

S_ES = read_stata("event_study")

FIXTURE_CSV = "tests/stata/fixtures/inputs/df_event_study.csv"


@pytest.fixture(scope="module")
def df_es() -> pd.DataFrame:
    df = pd.read_csv(FIXTURE_CSV)
    df["treated_event_time"] = np.where(df["treated"] == 1, df["post"] - 1, np.nan)
    return df


def _period_from_oe_name(name: str) -> float:
    """Extract the event period from a formulaic column name like
    ``C(treated_event_cat, Treatment(-1))[T.0.0]``."""
    raw = name.rsplit("[T.", 1)[-1].rstrip("]")
    return float(raw)


@pytest.mark.parametrize(
    ("prefix", "formula", "extra"),
    [
        ("m1_", "y ~ treated * post", {}),            # no covariates
        ("m2_", "y ~ treated * post + x", {"x": "x"}),  # with covariate x
    ],
    ids=["m1", "m2"],
)
def test_event_study_parity(df_es, prefix, formula, extra):
    """Compare vm.event_study() against the Stata fixture at rtol=1e-6.

    N and df_r are asserted *before* coefficient/sigma checks: if the sample
    differs, no downstream comparison is meaningful.
    """
    s = S_ES
    r = vm.event_study(formula, data=df_es, treatment="treated", post="post", vcov="HC2")

    assert r.nobs == int(s[f"{prefix}N"])
    npt.assert_equal(r.nobs - len(r.coefficients), int(s[f"{prefix}df_r"]))
    npt.assert_allclose(r.r_squared, s[f"{prefix}r2"], rtol=1e-6)

    ev_col = [c for c in r.coefficients.index if "event_cat" in c]
    assert len(ev_col) == 1
    ev = r.event_coefficients.set_index("period")
    ci = r.conf_int

    for oe_name, suffix in {"Intercept": "Intercept", ev_col[0]: "post", **extra}.items():
        if "event_cat" in oe_name:
            # Match by period label in event_coefficients; SE/t/p live in the
            # flat coefficient arrays.
            period = _period_from_oe_name(oe_name)
            assert period in ev.index, f"Period {period} not found in event_coefficients"
            coef, ci_l, ci_u = (ev.loc[period, k] for k in ("estimate", "conf_low", "conf_high"))
        else:
            coef = r.coefficients[oe_name]
            ci_l, ci_u = float(ci.loc[oe_name, "lower"]), float(ci.loc[oe_name, "upper"])
        npt.assert_allclose(
            [coef, r.std_errors[oe_name], r.t_stats[oe_name], ci_l, ci_u],
            [s[f"{prefix}{k}_{suffix}"] for k in ("coef", "se", "t", "ci95l", "ci95u")],
            rtol=1e-6, err_msg=oe_name,
        )
        # p-values in extreme tails amplify small t-differences; use relaxed tol
        npt.assert_allclose(r.p_values[oe_name], s[f"{prefix}p_{suffix}"], rtol=1e-4)
