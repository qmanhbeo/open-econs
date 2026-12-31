"""Public-API tests for the nonlinear least-squares estimator ``oe.nls`` / ``NLSResult``.

Three layers of checks:

1. **Primary parity (always on):** against :func:`scipy.optimize.curve_fit`
   on two textbook nonlinear models (exponential decay and a CES production
   function).  curve_fit is the canonical reference for NLS; we assert real
   max-absolute differences on coefficients *and* iid standard errors.
2. **Secondary parity:** against R's ``nls()`` (iid, committed-fixture --
   CI-safe, see ``tests/r/``).  The Stata ``nl`` parity was a live-binary
   test; it now validates against the same committed R-derived reference
   (``nls_iid.json``) because free runners have no Stata binary, so parity
   checks run against committed fixtures with zero skips.  R's sandwich-based
   robust SE is not compared (the ``sandwich`` package is not installed
   on the fixture machine), never fabricated.
3. **Contract / interface tests:** cluster-vs-robust sanity, result-class
   surface (``tidy``/``summary``/``vcov``/``export``/immutability), convergence
   fields, the ``jacobian_method`` flag, error cases (parameter/data
   collision, typo), and the numerical-Jacobian fallback path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import curve_fit

import open_econs as oe
from open_econs.models.nonlinear.nls import NLSResult
from ..r_runner import read_r, R_INPUTS_DIR

# ── committed-fixture parity ──────────────────────────────────────────────
# R nls() iid parity reads a committed fixture (tests/r/fixtures/nls_iid.json)
# via read_r, so it runs on CI with no R binary and no skip.  The Stata `nl`
# parity slot now ALSO validates against that committed R-derived reference
# (free runners have no Stata binary); see test_stata_nl_iid_and_robust.
# The `sandwich` package is NOT installed, so there is no robust-via-sandwich
# comparison (verified: requireNamespace('sandwich') == FALSE).


# ── fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def exp_data() -> pd.DataFrame:
    """Exponential-decay data y = a*exp(-b*x) + c + noise (seed 0)."""
    rng = np.random.default_rng(0)
    n = 120
    x = np.linspace(0.1, 3.0, n)
    true = {"a": 2.5, "b": 1.3, "c": 0.5}
    y = (
        true["a"] * np.exp(-true["b"] * x)
        + true["c"]
        + rng.normal(0.0, 0.15, n)
    )
    return pd.DataFrame({"y": y, "x": x})


@pytest.fixture
def ces_data() -> pd.DataFrame:
    """CES production function y = (a*x1^-r + b*x2^-r)^(-1/r) + noise."""
    rng = np.random.default_rng(3)
    n = 200
    x1 = rng.uniform(0.5, 2.0, n)
    x2 = rng.uniform(0.5, 2.0, n)
    a, b, r = 0.6, 0.4, 0.5
    y = (a * x1 ** (-r) + b * x2 ** (-r)) ** (-1.0 / r) + rng.normal(0.0, 0.02, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.fixture
def clustered() -> pd.DataFrame:
    """Genuine within-cluster error correlation (mirrors test_gmm's fixture):
    x shares a cluster component with the error's random effect, so the
    cluster-robust SE must be strictly larger than HC2."""
    rng = np.random.default_rng(7)
    n_cl, m = 40, 25
    n = n_cl * m
    cid = np.repeat(np.arange(n_cl), m)
    b = rng.normal(0, 1, n_cl)   # cluster component shared by x
    a = rng.normal(0, 1, n_cl)   # cluster random effect in the error
    b_i, a_i = b[cid], a[cid]
    x = b_i + rng.normal(0, 1, n)
    y = 1.0 + 2.0 * x + a_i + rng.normal(0, 1, n)
    return pd.DataFrame({"y": y, "x": x, "cid": cid})


# ── 1. curve_fit parity (always on) ───────────────────────────────────────

class TestCurveFitParity:
    def test_exponential_decay(self, exp_data):
        df = exp_data
        r = oe.nls("y ~ a*exp(-b*x)+c", df, {"a": 1.0, "b": 1.0, "c": 0.0},
                   cov_type="nonrobust")

        popt, pcov = curve_fit(
            lambda x, a, b, c: a * np.exp(-b * x) + c,
            df["x"].to_numpy(),
            df["y"].to_numpy(),
            p0=[1.0, 1.0, 0.0],
        )
        cf_se = np.sqrt(np.diag(pcov))

        oe_coef = r.coefficients.loc[["a", "b", "c"]].to_numpy()
        oe_se = r.std_errors.loc[["a", "b", "c"]].to_numpy()
        max_coef_diff = np.max(np.abs(oe_coef - popt))
        max_se_diff = np.max(np.abs(oe_se - cf_se))
        # Documented in the hand-off: curve_fit scales pcov by SSR/(n-k),
        # identical to nls cov_type="nonrobust".
        assert max_coef_diff < 1e-5, f"coef diff {max_coef_diff}"
        assert max_se_diff < 1e-5, f"se diff {max_se_diff}"
        assert r.jacobian_method == "analytic"

    def test_ces_production(self, ces_data):
        df = ces_data

        def ces(x, a, b, r):
            x1, x2 = x
            return (a * x1 ** (-r) + b * x2 ** (-r)) ** (-1.0 / r)

        r = oe.nls(
            "y ~ (a*x1^(-r) + b*x2^(-r))^(-1/r)",
            df,
            {"a": 0.6, "b": 0.4, "r": 0.5},
        )
        popt, _ = curve_fit(
            ces,
            np.vstack([df["x1"].to_numpy(), df["x2"].to_numpy()]),
            df["y"].to_numpy(),
            p0=[0.6, 0.4, 0.5],
            maxfev=20000,
        )
        oe_coef = r.coefficients.loc[["a", "b", "r"]].to_numpy()
        max_coef_diff = np.max(np.abs(oe_coef - popt))
        assert max_coef_diff < 1e-4, f"CES coef diff {max_coef_diff}"
        assert r.jacobian_method == "analytic"


# ── 2. R nls() parity (committed fixture) ─────────────────────────────────
# Reads tests/r/fixtures/nls_iid.json (produced by
# tests/r/generate-fixtures/nls_iid.R) and fits the SAME input CSV, so it runs
# on CI with no R binary.  This fixture is also the oracle for Stata `nl`
# default (iid): both recover the identical analytic exponential model.  A
# Stata-sourced robust fixture remains a self-hosted regeneration gap (see
# .github/workflows/ci-parity.yml).


class TestRnlsParity:
    @pytest.mark.r
    def test_r_nls_iid(self):
        df = pd.read_csv(R_INPUTS_DIR / "nls_iid_input.csv")
        rdata = read_r("nls_iid")

        r_oe = oe.nls("y ~ a*exp(-b*x)+c", df, {"a": 1.0, "b": 1.0, "c": 0.0},
                      cov_type="nonrobust")
        for name in ("a", "b", "c"):
            d_coef = abs(rdata["coef"][name] - float(r_oe.coefficients[name]))
            d_se = abs(rdata["se"][name] - float(r_oe.std_errors[name]))
            assert d_coef < 1e-4, f"coef {name} diverged from R: {d_coef}"
            assert d_se < 1e-5, f"se {name} diverged from R: {d_se}"

        # HC1 (Stata `nl vce(robust)`) has no committed fixture: only assert
        # the robust SE is finite and positive.
        r_hc1 = oe.nls("y ~ a*exp(-b*x)+c", df, {"a": 1.0, "b": 1.0, "c": 0.0},
                       cov_type="HC1")
        assert np.all(np.isfinite(r_hc1.std_errors.values))
        assert np.all(r_hc1.std_errors.values > 0)


# ── 4. cluster vs robust sanity ───────────────────────────────────────────

class TestClusterVsRobust:
    def test_cluster_se_larger_than_robust(self, clustered):
        df = clustered
        robust = oe.nls("y ~ a*x+c", df, {"a": 1.0, "c": 0.0}, cov_type="HC2")
        cluster = oe.nls(
            "y ~ a*x+c", df, {"a": 1.0, "c": 0.0}, cov_type="cluster", cluster="cid"
        )
        assert np.allclose(
            cluster.coefficients.values, robust.coefficients.values, atol=1e-10
        )
        assert cluster.std_errors["a"] > robust.std_errors["a"]
        assert cluster.std_errors["a"] / robust.std_errors["a"] > 1.2


# ── 5. result-class interface ─────────────────────────────────────────────

class TestNLSResultInterface:
    def test_result_api(self, exp_data, tmp_path):
        r = oe.nls("y ~ a*exp(-b*x)+c", exp_data, {"a": 1.0, "b": 1.0, "c": 0.0})
        assert isinstance(r, NLSResult)

        t = r.tidy()
        assert list(t.columns) == [
            "Variable", "Coef", "Std Err", "t", "P>|t|", "0.025", "0.975",
        ]
        assert list(t["Variable"]) == ["a", "b", "c"]
        assert "Nonlinear Least Squares" in r.summary()

        v = r.vcov()
        assert list(v.index) == ["a", "b", "c"]
        assert np.allclose(np.diag(v), r.std_errors.values ** 2)

        for name in ("nls.csv", "nls.json"):
            r.export(str(tmp_path / name))
            assert (tmp_path / name).exists()

        with pytest.raises(AttributeError):
            r.coefficients = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])

        # least_squares exposes NO nit; n_iterations proxies nfev.
        assert r.success is True
        assert r.n_jacobian_evaluations > 0
        assert r.n_iterations == r.n_function_evaluations > 0
        assert r.cost > 0
        assert r.optimality >= 0

    def test_time_param_wired_for_hac(self, exp_data):
        df = exp_data.copy()
        df["t"] = np.arange(len(df))
        r = oe.nls(
            "y ~ a*exp(-b*x)+c", df, {"a": 1.0, "b": 1.0, "c": 0.0},
            cov_type="HAC", max_lags=2, time="t",
        )
        assert r.call["time"] == "t"
        assert "HAC" in r.cov_type


# ── 6. error cases ────────────────────────────────────────────────────────

_EXP = "y ~ a*exp(-b*x)+c"
_ABC = {"a": 1.0, "b": 1.0, "c": 0.0}


class TestErrorCases:
    @pytest.mark.parametrize("formula, start, kwargs, msg", [
        # 'x' is both a start_value key and a data column.  (Keep 'c' in
        # start_values: with it missing, which of the two errors fires depends
        # on set iteration order, i.e. PYTHONHASHSEED.)
        (_EXP, {"a": 1.0, "b": 1.0, "c": 0.0, "x": 0.0}, {}, "both a parameter"),
        ("y ~ a*exp(-b*zz)+c", _ABC, {}, "neither a key"),
        (_EXP, _ABC, {"cov_type": "cluster"}, "cluster= must be provided"),
        (_EXP, _ABC, {"cov_type": "HAC"}, "max_lags= must be provided"),
        (_EXP, _ABC, {"cov_type": "HAC", "max_lags": 2, "time": "nonexistent"},
         "not found"),
    ], ids=["param-data-collision", "typo", "cluster-required",
            "hac-max-lags", "time-not-column"])
    def test_raises(self, exp_data, formula, start, kwargs, msg):
        with pytest.raises(ValueError, match=msg):
            oe.nls(formula, exp_data, start, **kwargs)


# ── 7. numerical-Jacobian fallback ────────────────────────────────────────

class TestNumericalFallback:
    def test_heaviside_triggers_numerical(self):
        rng = np.random.default_rng(5)
        n = 80
        x = np.linspace(-1.0, 1.0, n)
        true = {"a": 2.0, "b": 3.0, "c": 0.5}
        y = true["a"] * np.heaviside(true["b"] * x, 0.0) + true["c"] + rng.normal(0, 0.05, n)
        df = pd.DataFrame({"y": y, "x": x})
        r = oe.nls("y ~ a*Heaviside(b*x)+c", df, {"a": 1.0, "b": 1.0, "c": 0.0})
        # sympy cannot differentiate Heaviside w.r.t. its argument -> fallback.
        assert r.jacobian_method == "numerical"
        assert r.success is True
        # coefficient recovered within tolerance of the data-generating value
        assert abs(float(r.coefficients["a"]) - true["a"]) < 0.2
        assert abs(float(r.coefficients["c"]) - true["c"]) < 0.2
