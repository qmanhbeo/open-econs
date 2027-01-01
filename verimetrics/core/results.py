import warnings
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats as _stats
from statsmodels.stats.diagnostic import het_breuschpagan as _het_breuschpagan
from statsmodels.stats.stattools import durbin_watson as _durbin_watson

from verimetrics._version import __version__
from verimetrics.core.base import BaseModel
from verimetrics.core.diagnostics import (
    breusch_godfrey as _breusch_godfrey,
)
from verimetrics.core.diagnostics import (
    cooks_distance as _cooks_distance,
)
from verimetrics.core.diagnostics import dfbeta as _dfbeta_raw
from verimetrics.core.diagnostics import dfbetas as _dfbetas
from verimetrics.core.diagnostics import leverage as _leverage
from verimetrics.core.diagnostics import ljung_box as _ljung_box
from verimetrics.core.diagnostics import white_heteroskedasticity as _white
from verimetrics.core.tidy import stata_table
from verimetrics.errors import SpecificationError

if TYPE_CHECKING:
    from verimetrics.models.causal.placebo import PlaceboSpaceResult, PlaceboTimeResult


def _ramsey_reset(
    fitted: np.ndarray, resid: np.ndarray, power: int = 3,
) -> tuple[float, float]:
    n = len(resid)
    y_hat_sq = np.column_stack([fitted ** p for p in range(2, power + 1)])
    X_aug = np.column_stack([np.ones(n), fitted, y_hat_sq])
    beta = np.linalg.lstsq(X_aug, fitted + resid, rcond=None)[0]
    pred_aug = X_aug @ beta
    resid_aug = (fitted + resid) - pred_aug
    ssr_r = np.sum(resid ** 2)
    ssr_u = np.sum(resid_aug ** 2)
    k = 1
    m = power - 1
    df_num = m
    df_den = n - k - m - 1
    if df_den <= 0 or ssr_u <= 0:
        return (float("nan"), float("nan"))
    f_stat = ((ssr_r - ssr_u) / m) / (ssr_u / df_den)
    p_val = 1.0 - _stats.f.cdf(f_stat, df_num, df_den)
    return (float(f_stat), float(p_val))


class OLSResult(BaseModel):
    """Result of an OLS (or WLS / robust / clustered) linear regression.

    Immutable result with a uniform interface: ``.tidy()`` (coefficients, SEs,
    t/z-stats, p-values, CI), ``.summary()`` (text), ``.export()``
    (CSV/JSON/Pickle), ``.vcov()``, ``.to_latex()`` / ``.to_html()``, plus
    diagnostics ``.wald_test()`` / ``.f_test()`` and ``.ramsey_reset()`` for
    functional-form misspecification.
    """
    def __init__(
        self,
        *,
        formula: str,
        rhs_formula: str,
        nobs: int,
        df_resid: int,
        df_model: int,
        cov_type: str,
        coefficients: pd.Series,
        std_errors: pd.Series,
        t_stats: pd.Series,
        p_values: pd.Series,
        conf_int: pd.DataFrame,
        r_squared: float,
        adj_r_squared: float,
        f_statistic: float,
        f_p_value: float,
        rsd: float,
        llf: float,
        aic: float,
        bic: float,
        fitted: pd.Series,
        residuals: pd.Series,
        call: dict[str, Any],
        model_spec: Any = None,
        condition_number: float = 0.0,
        _X: pd.DataFrame | None = None,
        _fit: Any = None,
    ) -> None:
        self.formula = formula
        self.rhs_formula = rhs_formula
        self.data_shape = (nobs, coefficients.shape[0])
        self.vcov_label = cov_type
        self.call = call
        self.timestamp = datetime.now()
        self.package_version = __version__

        self.nobs = nobs
        self.df_resid = df_resid
        self.df_model = df_model
        self.coefficients = coefficients
        self.std_errors = std_errors
        self.t_stats = t_stats
        self.p_values = p_values
        self.conf_int = conf_int
        self.r_squared = r_squared
        self.adj_r_squared = adj_r_squared
        self.f_statistic = f_statistic
        self.f_p_value = f_p_value
        self.rsd = rsd
        self.llf = llf
        self.aic = aic
        self.bic = bic
        self.fitted_values = fitted if fitted is not None else pd.Series(dtype=float)
        self.residuals = residuals
        self._model_spec = model_spec
        self.condition_number = condition_number
        self._X = _X
        self._fit = _fit

        self._freeze()

    def tidy(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "term": self.coefficients.index,
            "estimate": self.coefficients.values,
            "std_error": self.std_errors.values,
            "statistic": self.t_stats.values,
            "p_value": self.p_values.values,
            "conf_low": self.conf_int["lower"].values,
            "conf_high": self.conf_int["upper"].values,
        })
        df.index.name = None
        return df

    def summary(self) -> str:
        llf_str = f"{self.llf:.3f}" if self.llf is not None and not self._isnan(self.llf) else "N/A"
        aic_str = f"{self.aic:.2f}" if self.aic is not None and not self._isnan(self.aic) else "N/A"
        bic_str = f"{self.bic:.2f}" if self.bic is not None and not self._isnan(self.bic) else "N/A"
        header = (
            f"                            OLS Regression Results                            \n"
            f"======================================================================\n"
            f"Dep. Variable:               {self.formula.split('~')[0].strip()}\n"
            f"No. Observations:            {self.nobs}\n"
            f"Df Residuals:                {self.df_resid}\n"
            f"Df Model:                    {self.df_model}\n"
            f"Covariance Type:             {self.vcov_label}\n"
            f"R-squared:                   {self.r_squared:.6f}\n"
            f"Adj. R-squared:           {self.adj_r_squared:.6f}\n"
            f"Condition No.:               {self._fmt(self.condition_number, '.2e')}\n"
f"F-statistic ({self.vcov_label}):     {self._fmt(self.f_statistic, '.4f')}\n"
f"Prob (F-statistic):          {self._fmt(self.f_p_value, '.6e')}\n"
            f"Log-Likelihood:              {llf_str}\n"
            f"AIC:                         {aic_str}\n"
            f"BIC:                         {bic_str}\n"
            f"======================================================================\n"
        )
        tbl = stata_table(self.tidy(), "t").to_string(index=False) + self._omitted_note()
        diag = self._diagnostics_dict()
        diag_lines = []
        try:
            jb_s, jb_p = diag.get("jarque_bera", (float("nan"), float("nan")))
            diag_lines.append(f"Jarque-Bera (chi2={jb_s:.3f}, p={jb_p:.4f})")
        except Exception:
            diag_lines.append("Jarque-Bera: N/A")
        try:
            bp_s, bp_p = diag.get("breusch_pagan", (float("nan"), float("nan")))
            diag_lines.append(f"Breusch-Pagan (LM={bp_s:.3f}, p={bp_p:.4f})")
        except Exception:
            diag_lines.append("Breusch-Pagan: N/A")
        try:
            dw = diag.get("durbin_watson", (float("nan"),))[0]
            diag_lines.append(f"Durbin-Watson:                  {dw:.4f}")
        except Exception:
            diag_lines.append("Durbin-Watson: N/A")
        try:
            rs_s, rs_p = diag.get("ramsey_reset", (float("nan"), float("nan")))
            diag_lines.append(f"Ramsey RESET (F={rs_s:.3f}, p={rs_p:.4f})")
        except Exception:
            diag_lines.append("Ramsey RESET: N/A")
        diag_str = "\n".join(diag_lines)
        return (
            header + tbl +
            "\n======================================================================\n"
            f"Diagnostics:\n{diag_str}\n"
            "======================================================================\n"
        )

    def _isnan(self, v: float) -> bool:
        try:
            return bool(np.isnan(v))
        except (TypeError, ValueError):
            return True

    def _fmt(self, v: float, spec: str) -> str:
        if self._isnan(v):
            return "N/A"
        return f"{v:{spec}}"

    def _diagnostics_dict(self) -> dict[str, tuple[float, float]]:
        """Internal dict form consumed by ``summary()``.

        Kept as a private helper so ``summary()`` keeps working while the
        public ``diagnostics()`` returns a DataFrame (roadmap v1.3).
        """
        res = self.residuals.values.ravel()
        fitted = self.fitted_values.values.ravel()
        results: dict[str, tuple[float, float]] = {}
        from scipy.stats import jarque_bera as _jb
        jb_stat, jb_p = _jb(res)
        results["jarque_bera"] = (float(jb_stat), float(jb_p))
        dw = _durbin_watson(res)
        results["durbin_watson"] = (float(dw), float("nan"))
        # Breusch-Pagan needs a regressor besides the constant.
        if self._X is not None and len(self._X) == len(res) and self._X.shape[1] >= 2:
            X_vals = self._X.values.astype(float)
            bp_stat, bp_p, _, _ = _het_breuschpagan(res, X_vals)
            results["breusch_pagan"] = (float(bp_stat), float(bp_p))
        reset_stat, reset_p = _ramsey_reset(fitted, res, power=3)
        results["ramsey_reset"] = (float(reset_stat), float(reset_p))
        return results

    def diagnostics_table(self) -> pd.DataFrame:
        """Summary table of post-estimation diagnostics.

        Returns a ``pd.DataFrame`` with one row per diagnostic and columns
        ``statistic`` / ``p_value`` / ``df`` where applicable. Covers Jarque-Bera,
        Breusch-Pagan, White, Breusch-Godfrey, Ramsey RESET, Durbin-Watson,
        Ljung-Box, and the condition number.
        """
        res = self.residuals.values.ravel()
        fitted = self.fitted_values.values.ravel()
        from scipy.stats import jarque_bera as _jb

        rows: list[dict[str, Any]] = []
        jb_stat, jb_p = _jb(res)
        rows.append({"test": "jarque_bera", "statistic": float(jb_stat), "p_value": float(jb_p), "df": float("nan")})
        # Breusch-Pagan needs a regressor besides the constant.
        if self._X is not None and len(self._X) == len(res) and self._X.shape[1] >= 2:
            X_vals = self._X.values.astype(float)
            bp_stat, bp_p, _, _ = _het_breuschpagan(res, X_vals)
            rows.append({"test": "breusch_pagan", "statistic": float(bp_stat), "p_value": float(bp_p), "df": float("nan")})
            white = _white(res, X_vals, interaction=True)
            rows.append({"test": "white", "statistic": white["white_stat"], "p_value": white["white_pvalue"], "df": white["df"]})
            bg = _breusch_godfrey(res, X_vals, lags=1)
            rows.append({"test": "bgodfrey", "statistic": bg["lm_stat"], "p_value": bg["lm_pvalue"], "df": bg["df"]})
        else:
            rows.append({"test": "breusch_pagan", "statistic": float("nan"), "p_value": float("nan"), "df": float("nan")})
            rows.append({"test": "white", "statistic": float("nan"), "p_value": float("nan"), "df": float("nan")})
            rows.append({"test": "bgodfrey", "statistic": float("nan"), "p_value": float("nan"), "df": float("nan")})
        reset_stat, reset_p = _ramsey_reset(fitted, res, power=3)
        rows.append({"test": "ramsey_reset", "statistic": float(reset_stat), "p_value": float(reset_p), "df": float("nan")})
        dw = _durbin_watson(res)
        rows.append({"test": "durbin_watson", "statistic": float(dw), "p_value": float("nan"), "df": float("nan")})
        lb = _ljung_box(res, lags=1, box_pierce=False)
        rows.append({"test": "ljung_box", "statistic": lb["lb_stat"], "p_value": lb["lb_pvalue"], "df": float("nan")})
        rows.append({"test": "condition_number", "statistic": float(self.condition_number), "p_value": float("nan"), "df": float("nan")})
        return pd.DataFrame(rows, columns=["test", "statistic", "p_value", "df"])

    def bg_test(self, lags: int = 1) -> dict[str, float]:
        """Breusch-Godfrey LM test for autocorrelation in residuals.

        Matches Stata ``estat bgodfrey`` (auxiliary regression includes the
        full design matrix with constant + ``lags`` lagged residuals; LM ~
        chi2(lags)). Returns ``lm_stat``, ``lm_pvalue``, ``f_stat``,
        ``f_pvalue``, ``df``.

        FOOTGUN: ``self._X`` must contain the constant column — Stata includes
        it in the auxiliary regressors. Raises ``ValueError`` if ``_X`` is
        unavailable.
        """
        if self._X is None:
            raise SpecificationError("bg_test requires the design matrix (self._X); unavailable for this result.")
        return _breusch_godfrey(self.residuals.values, self._X.values, lags=lags)

    def white_test(self, interaction: bool = True) -> dict[str, float]:
        """White's general heteroskedasticity test.

        Matches Stata ``estat imtest, white``. Returns ``white_stat``,
        ``white_pvalue``, ``df``. Raises ``ValueError`` if ``_X`` is
        unavailable.
        """
        if self._X is None:
            raise SpecificationError("white_test requires the design matrix (self._X); unavailable for this result.")
        return _white(self.residuals.values, self._X.values, interaction=interaction)

    def ljung_box(self, lags: int = 1, box_pierce: bool = False) -> dict[str, float]:
        """Ljung-Box Q test on residuals. Returns ``lb_stat``, ``lb_pvalue``."""
        return _ljung_box(self.residuals.values, lags=lags, box_pierce=box_pierce)

    def cooks_distance(self) -> pd.Series:
        """Cook's distance per observation. Matches Stata ``predict, cooksd``."""
        if self._X is None:
            raise SpecificationError("cooks_distance requires the design matrix (self._X).")
        vals = _cooks_distance(self.residuals.values, self._X.values)
        return pd.Series(vals, index=self.residuals.index, name="cooks_distance")

    def leverage(self) -> pd.Series:
        """Leverage = diagonal of the hat matrix. Matches Stata ``predict, leverage``."""
        if self._X is None:
            raise SpecificationError("leverage requires the design matrix (self._X).")
        vals = _leverage(self._X.values)
        return pd.Series(vals, index=self.residuals.index, name="leverage")

    def dfbetas(self, backend: str = "stata_r") -> pd.DataFrame:
        """Standardized DFBETAS (b_j - b_{j(-i)}) / SE_j(-i), one row per obs.

        Columns = parameter names. Matches R ``dfbetas`` / Stata
        ``predict, dfbeta`` standardization. For Stata's RAW ``dfbeta``
        (which drops the constant by default) use ``dfbeta()``.

        ``backend`` selects the leave-one-out standard-error convention
        (AGENTS.md rule 15): ``"stata_r"`` (default, the authoritative Stata/R
        target) or ``"statsmodels"`` (reproduces
        ``statsmodels.OLSInfluence.dfbetas``). The two coincide numerically to
        machine precision; the toggle makes the choice explicit and auditable.
        """
        if self._X is None:
            raise SpecificationError("dfbetas requires the design matrix (self._X).")
        vals = _dfbetas(
            self._X.values, self.coefficients.values, self.residuals.values, backend=backend
        )
        return pd.DataFrame(vals, index=self.residuals.index, columns=self.coefficients.index)

    def dfbeta(self) -> pd.DataFrame:
        """Raw DFBETA = b_j - b_{j(-i)}, one row per obs, columns = param names.

        Matches Stata's ``dfbeta`` command (raw difference). NOTE Stata's
        ``dfbeta`` drops the constant column by default; this method returns
        all parameters including the constant so callers can slice as needed.
        """
        if self._X is None:
            raise SpecificationError("dfbeta requires the design matrix (self._X).")
        vals = _dfbeta_raw(self._X.values, self.coefficients.values, self.residuals.values)
        return pd.DataFrame(vals, index=self.residuals.index, columns=self.coefficients.index)

    def influence(self) -> dict[str, Any]:
        """One-shot influence summary.

        Returns ``cooks_distance`` (Series), ``leverage`` (Series),
        ``dfbetas`` (DataFrame), ``resid_studentized`` (externally
        studentized residuals, Series), and ``dffits`` (Series).
        """
        if self._X is None:
            raise SpecificationError("influence requires the design matrix (self._X).")
        cooks = self.cooks_distance()
        lev = self.leverage()
        dbeta = self.dfbetas()
        Xv = self._X.values.astype(float)
        res = self.residuals.values.ravel()
        n, k = Xv.shape
        hat = np.diag(Xv @ np.linalg.inv(Xv.T @ Xv) @ Xv.T)
        s2 = np.sum(res ** 2) / (n - k)
        with np.errstate(divide="ignore", invalid="ignore"):
            rstud = (res / np.sqrt(1.0 - hat)) / np.sqrt(s2)
            stud_t = rstud / np.sqrt(max(n - k - 1, 1) / (n - k))
        resid_stud = pd.Series(rstud, index=self.residuals.index, name="resid_studentized")
        with np.errstate(divide="ignore", invalid="ignore"):
            dffits = stud_t * np.sqrt(hat / (1.0 - hat))
        dffits_s = pd.Series(dffits, index=self.residuals.index, name="dffits")
        return {
            "cooks_distance": cooks,
            "leverage": lev,
            "dfbetas": dbeta,
            "resid_studentized": resid_stud,
            "dffits": dffits_s,
        }

    def vcov(self) -> pd.DataFrame:
        # An explicitly stored covariance (multi-way cluster, Newey-West HAC,
        # or a linearmodels-backed result) takes precedence over the backend
        # fit object so the reported SEs stay consistent with vcov().
        cov_df = getattr(self, "_cov", None)
        if cov_df is not None:
            common = [c for c in self.coefficients.index if c in cov_df.index]
            return cov_df.loc[common, common]
        if self._fit is not None:
            cov = np.asarray(self._fit.cov_params(), dtype=float)
            # Align to the reported coefficients. The full design matrix
            # (self._X) keeps the (absorbed) Intercept column, while the
            # reported coefficients drop it for FE fits; slice accordingly.
            if self._X is not None and self._X.shape[1] == cov.shape[0]:
                full_names = list(self._X.columns)
            elif getattr(self._fit.model, "exog_names", None):
                full_names = list(self._fit.model.exog_names)
            else:
                full_names = list(self.coefficients.index)
            full = pd.DataFrame(cov, index=full_names, columns=full_names)
            common = [c for c in self.coefficients.index if c in full.index]
            if not common:
                common = full_names
            return full.loc[common, common]
        raise RuntimeError(
            "vcov() requires a fitted statsmodels result. "
            "This should not happen with the standard API."
        )

    def wald_test(self, r_matrix: Any) -> Any:
        """Wald test using OE's own covariance matrix.

        Parameters
        ----------
        r_matrix : str or array-like
            Constraint specification.  Accepts:
            - A string of the form ``"var1 = var2"`` or ``"var1 = 0"``.
            - A matrix R and vector r such that H0: R*b = r.

        Returns
        -------
        WaldTestResult
            Object with ``.statistic`` (chi2), ``.pvalue``, and ``.df``.
        """
        b, V, R, r_vec, q = self._parse_test_constraint(r_matrix)
        Rb = R @ b - r_vec
        RVR = R @ V @ R.T
        stat = float(Rb @ np.linalg.inv(RVR) @ Rb)
        pval = float(_stats.chi2.sf(stat, q))

        class WaldTestResult:
            def __init__(self, statistic: float, pvalue: float, df: int) -> None:
                self.statistic = statistic
                self.pvalue = pvalue
                self.df = df

        return WaldTestResult(stat, pval, q)

    def f_test(self, r_matrix: Any) -> Any:
        """F test using OE's own covariance matrix.

        Parameters
        ----------
        r_matrix : str or array-like
            Constraint specification (same as ``wald_test``).

        Returns
        -------
        FTestResult
            Object with ``.fvalue`` (F-statistic), ``.pvalue``, ``.df_denom``,
            ``.df_num``.
        """
        b, V, R, r_vec, q = self._parse_test_constraint(r_matrix)
        Rb = R @ b - r_vec
        RVR = R @ V @ R.T
        stat = float(Rb @ np.linalg.inv(RVR) @ Rb)
        f_stat = stat / q
        dfd = max(self.nobs - len(b), 1)
        pval = float(_stats.f.sf(f_stat, q, dfd))

        class FTestResult:
            def __init__(self, fvalue: float, pvalue: float, df_num: int, df_denom: int) -> None:
                self.fvalue = fvalue
                self.pvalue = pvalue
                self.df_num = df_num
                self.df_denom = df_denom

        return FTestResult(f_stat, pval, q, dfd)

    def _parse_test_constraint(
        self, r_matrix: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Parse a constraint specification into (b, V, R, r_vec, q)."""
        b = self.coefficients.values.astype(float)
        cov_df = getattr(self, "_cov", None)
        if cov_df is None:
            raise RuntimeError("No covariance matrix available for test.")
        common = [c for c in self.coefficients.index if c in cov_df.index]
        V = np.asarray(cov_df.loc[common, common].values, dtype=float)
        b = np.asarray(self.loc[common].values, dtype=float) if hasattr(self, "loc") else b
        # Re-index b to match V ordering
        b = np.array([self.coefficients[c] for c in common], dtype=float)

        names = list(common)

        if isinstance(r_matrix, str):
            R, r_vec = self._constraint_string_to_matrix(r_matrix, names)
        else:
            R = np.asarray(r_matrix, dtype=float)
            r_vec = np.zeros(R.shape[0])

        q = R.shape[0]
        return b, V, R, r_vec, q

    def _constraint_string_to_matrix(
        self, constraint: str, names: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Parse ``"var1 = var2"`` or ``"var1 = 0"`` into R, r."""
        parts = constraint.split("=")
        if len(parts) != 2:
            raise SpecificationError(
                f"Constraint must be of the form 'var1 = var2' or 'var1 = 0', "
                f"got: '{constraint}'"
            )
        left = parts[0].strip()
        right = parts[1].strip()

        k = len(names)
        R = np.zeros((1, k))
        r_val = 0.0

        def _coef_index(name: str) -> int:
            if name in names:
                return names.index(name)
            raise SpecificationError(
                f"Coefficient '{name}' not found in model. "
                f"Available coefficients: {names}"
            )

        if right == "0":
            R[0, _coef_index(left)] = 1.0
        else:
            # left - right = 0 → R * b = 0
            R[0, _coef_index(left)] = 1.0
            R[0, _coef_index(right)] = -1.0

        return R, np.array([r_val])

    def predict(self, newdata: pd.DataFrame | None = None) -> pd.Series:
        if newdata is None:
            return self.fitted_values
        try:
            if self._model_spec is not None:
                matrices = self._model_spec.get_model_matrix(newdata, na_action="drop")
                if hasattr(matrices, "rhs"):
                    XX = matrices.rhs
                    XX = self._drop_omitted(XX)
                else:
                    XX = matrices
                    XX = self._drop_omitted(XX)
            else:
                from formulaic import Formula
                matrices = Formula(self.rhs_formula).get_model_matrix(newdata, na_action="drop")
                XX = matrices.rhs if hasattr(matrices, "rhs") else matrices
                XX = self._drop_omitted(XX)
        except Exception as e:
            msg = str(e)
            if "not present in the dataset" in msg or "is not present" in msg:
                import re as _re
                m = _re.search(r"`(\w+)`", msg)
                bad_col = m.group(1) if m else self.rhs_formula
                from verimetrics._internal.errors import missing_column_error
                raise missing_column_error(bad_col, newdata.columns.tolist()) from e
            raise
        pred = pd.Series(
            np.dot(XX.values, self.coefficients.values),
            index=XX.index,
            name="predicted",
        )
        return pred

    def plot(self) -> None:
        warnings.warn(
            "OLSResult.plot() is deprecated in v0.8 and will be removed in v0.9. "
            "This method is a generic R plot(lm) replica that does not use OE's "
            "own diagnostics (Jarque-Bera, Breusch-Pagan, Durbin-Watson, Ramsey "
            "RESET). Use self.diagnostics_table() for the actual test statistics and "
            "matplotlib (via pip install verimetrics[plot]) for residual visuals.",
            DeprecationWarning,
            stacklevel=2,
        )
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "plot() requires matplotlib. Install it with: "
                "pip install verimetrics[plot]  or  pip install matplotlib"
            )
        res = self.residuals.values.ravel()
        fitted = self.fitted_values.values.ravel()
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
        ax1.scatter(fitted, res, alpha=0.5, s=20)
        ax1.axhline(0, color="red", linestyle="--", linewidth=1)
        ax1.set_xlabel("Fitted values")
        ax1.set_ylabel("Residuals")
        ax1.set_title("Residuals vs Fitted")
        from scipy.stats import probplot
        probplot(res, dist="norm", plot=ax2)
        ax2.get_lines()[0].set_marker("o")
        ax2.get_lines()[0].set_markersize(3)
        ax2.get_lines()[0].set_alpha(0.5)
        ax2.set_title("Normal Q-Q")
        sqrt_abs_res = np.sqrt(np.abs(res))
        ax3.scatter(fitted, sqrt_abs_res, alpha=0.5, s=20)
        ax3.set_xlabel("Fitted values")
        ax3.set_ylabel("Sqrt(|Residuals|)")
        ax3.set_title("Scale-Location")
        ax4.text(0.5, 0.5, "Leverage plot: planned for v0.4 — see DeprecationWarning above", ha="center", va="center", transform=ax4.transAxes)
        ax4.set_title("Residuals vs Leverage")
        fig.tight_layout()
        plt.show()


class BinaryResult(BaseModel):
    """Result of a binary-choice (logit or probit) regression.

    Immutable result with the uniform interface (``.tidy()``, ``.summary()``,
    ``.export()``, ``.vcov()``, ``.to_latex()`` / ``.to_html()``).  Adds
    ``.margins()`` (average marginal effects at the mean) and ``.predict()``
    (fitted probabilities).  Standard errors and z-stats are reported on the
    index (latent) scale.
    """
    def __init__(
        self,
        *,
        formula: str,
        rhs_formula: str,
        nobs: int,
        df_resid: int,
        df_model: int,
        cov_type: str,
        coefficients: pd.Series,
        std_errors: pd.Series,
        z_stats: pd.Series,
        p_values: pd.Series,
        conf_int: pd.DataFrame,
        llf: float,
        aic: float,
        bic: float,
        pseudo_r2: float,
        fitted: pd.Series,
        call: dict[str, Any],
        model_type: str,
        _fit: Any = None,
    ) -> None:
        self.formula = formula
        self.rhs_formula = rhs_formula
        self.data_shape = (nobs, coefficients.shape[0])
        self.vcov_label = cov_type
        self.call = call
        self.timestamp = datetime.now()
        self.package_version = __version__

        self.nobs = nobs
        self.df_resid = df_resid
        self.df_model = df_model
        self.coefficients = coefficients
        self.std_errors = std_errors
        self.z_stats = z_stats
        self.p_values = p_values
        self.conf_int = conf_int
        self.llf = llf
        self.aic = aic
        self.bic = bic
        self.pseudo_r2 = pseudo_r2
        self.fitted_values = fitted if fitted is not None else pd.Series(dtype=float)
        self.model_type = model_type
        self._fit = _fit

        self._freeze()

    def tidy(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "term": self.coefficients.index,
            "estimate": self.coefficients.values,
            "std_error": self.std_errors.values,
            "statistic": self.z_stats.values,
            "p_value": self.p_values.values,
            "conf_low": self.conf_int["lower"].values,
            "conf_high": self.conf_int["upper"].values,
        })
        df.index.name = None
        return df

    def summary(self) -> str:
        llf_str = f"{self.llf:.3f}" if self.llf is not None and not self._isnan(self.llf) else "N/A"
        aic_str = f"{self.aic:.2f}" if self.aic is not None and not self._isnan(self.aic) else "N/A"
        bic_str = f"{self.bic:.2f}" if self.bic is not None and not self._isnan(self.bic) else "N/A"
        header = (
            f"                 {self.model_type.upper()} Regression Results                 \n"
            f"======================================================================\n"
            f"Dep. Variable:               {self.formula.split('~')[0].strip()}\n"
            f"Model:                       {self.model_type.title()}\n"
            f"No. Observations:            {self.nobs}\n"
            f"Df Residuals:                {self.df_resid}\n"
            f"Df Model:                    {self.df_model}\n"
            f"Pseudo R-squared:          {self.pseudo_r2:.6f}\n"
            f"Log-Likelihood:              {llf_str}\n"
            f"AIC:                         {aic_str}\n"
            f"BIC:                         {bic_str}\n"
            f"======================================================================\n"
        )
        tbl = stata_table(self.tidy(), "z").to_string(index=False) + self._omitted_note()
        return (
            header + tbl +
            "\n======================================================================\n"
        )

    def margins(self) -> pd.DataFrame:
        if self._fit is None:
            raise RuntimeError(
                "margins() requires a fitted statsmodels result. "
                "This should not happen with the standard logit()/probit() API."
            )
        margeff = self._fit.get_margeff(at="overall")
        non_const_vars = [c for c in self.coefficients.index if c != "Intercept"]
        df = pd.DataFrame({
            "term": non_const_vars,
            "estimate": margeff.margeff,
            "std_error": margeff.margeff_se,
            "statistic": margeff.tvalues,
            "p_value": margeff.pvalues,
            "conf_low": margeff.conf_int()[:, 0],
            "conf_high": margeff.conf_int()[:, 1],
        })
        df.index.name = None
        return df

    def vcov(self) -> pd.DataFrame:
        if self._fit is None:
            raise RuntimeError(
                "vcov() requires a fitted statsmodels result."
            )
        return pd.DataFrame(
            self._fit.cov_params(),
            index=self.coefficients.index,
            columns=self.coefficients.index,
        )

    def predict(self, newdata: pd.DataFrame | None = None, proba: bool = True) -> pd.Series:
        if newdata is None:
            return self.fitted_values if proba else pd.Series(
                (self.fitted_values >= 0.5).astype(int),
                index=self.fitted_values.index,
                name="predicted",
            )
        if self._fit is None:
            raise RuntimeError(
                "predict(newdata=...) requires a fitted statsmodels result."
            )
        from formulaic import Formula
        matrices = Formula(self.rhs_formula).get_model_matrix(newdata, na_action="drop")
        XX = matrices.rhs if hasattr(matrices, "rhs") else matrices
        XX = self._drop_omitted(XX)
        probs = self._fit.predict(XX)
        if proba:
            return pd.Series(probs, index=XX.index, name="predicted_proba")
        return pd.Series((probs >= 0.5).astype(int), index=XX.index, name="predicted")

    def _isnan(self, v: float) -> bool:
        try:
            return bool(np.isnan(v))
        except (TypeError, ValueError):
            return True


class CountResult(BaseModel):
    """Result of a count-data (Poisson PPML) fixed-effects regression.

    Immutable result with the uniform interface (``.tidy()``, ``.summary()``,
    ``.export()``, ``.vcov()``, ``.to_latex()`` / ``.to_html()``). Adds
    ``.irr()`` (incidence-rate ratios ``exp(beta)`` with delta-method SEs),
    ``.margins()`` (average marginal effects on the count scale), and
    ``.predict()`` (fitted conditional means ``mu_i``). Coefficients, SEs, and
    z-stats are reported on the **log (index) scale**, matching Stata
    ``ppmlhdfe`` and R ``fixest::fepois``.

    Notes
    -----
    ``vcov_backend`` (recorded in ``vcov_label``) controls the cluster/robust
    small-sample factor only; point estimates, deviance, and log-likelihood are
    identical across the ``"fixest"`` (R-parity, default) and ``"stata"``
    (``ppmlhdfe``-parity) conventions. See ``methodology/limited/poisson.md``.
    """

    def __init__(
        self,
        *,
        formula: str,
        rhs_formula: str,
        nobs: int,
        df_resid: int,
        df_model: int,
        cov_type: str,
        coefficients: pd.Series,
        std_errors: pd.Series,
        z_stats: pd.Series,
        p_values: pd.Series,
        conf_int: pd.DataFrame,
        llf: float,
        deviance: float,
        pseudo_r2: float,
        n_absorbed: int,
        fixed_effects: list[str],
        fitted: pd.Series,
        call: dict[str, Any],
        vcov_backend: str,
        _cov: pd.DataFrame,
        _fit: Any = None,
    ) -> None:
        self.formula = formula
        self.rhs_formula = rhs_formula
        self.data_shape = (nobs, coefficients.shape[0])
        self.vcov_label = cov_type
        self.call = call
        self.timestamp = datetime.now()
        self.package_version = __version__

        self.nobs = nobs
        self.df_resid = df_resid
        self.df_model = df_model
        self.coefficients = coefficients
        self.std_errors = std_errors
        self.z_stats = z_stats
        self.p_values = p_values
        self.conf_int = conf_int
        self.llf = llf
        self.deviance = deviance
        self.pseudo_r2 = pseudo_r2
        self.n_absorbed = n_absorbed
        self.fixed_effects = fixed_effects
        self.fitted_values = fitted if fitted is not None else pd.Series(dtype=float)
        self.model_type = "poisson"
        self.vcov_backend = vcov_backend
        self._cov = _cov
        self._fit = _fit

        self._freeze()

    def tidy(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "term": self.coefficients.index,
            "estimate": self.coefficients.values,
            "std_error": self.std_errors.values,
            "statistic": self.z_stats.values,
            "p_value": self.p_values.values,
            "conf_low": self.conf_int["lower"].values,
            "conf_high": self.conf_int["upper"].values,
        })
        df.index.name = None
        return df

    def irr(self) -> pd.DataFrame:
        """Incidence-rate ratios ``exp(beta)`` with delta-method SEs.

        Matches Stata ``ppmlhdfe, irr`` / ``poisson, irr``. The reported SE is
        ``exp(beta) * SE(beta)`` (delta method); CIs are the exponentiated
        coefficient CIs (equivalently ``exp(beta +/- z * SE)``).
        """
        beta = self.coefficients.values
        se = self.std_errors.values
        irr = np.exp(beta)
        irr_se = irr * se
        df = pd.DataFrame({
            "term": self.coefficients.index,
            "estimate": irr,
            "std_error": irr_se,
            "statistic": self.z_stats.values,
            "p_value": self.p_values.values,
            "conf_low": np.exp(self.conf_int["lower"].values),
            "conf_high": np.exp(self.conf_int["upper"].values),
        })
        df.index.name = None
        return df

    def summary(self) -> str:
        llf_str = f"{self.llf:.3f}" if self.llf is not None and not self._isnan(self.llf) else "N/A"
        dev_str = f"{self.deviance:.4f}" if self.deviance is not None and not self._isnan(self.deviance) else "N/A"
        fe_str = " + ".join(self.fixed_effects) if self.fixed_effects else "(none)"
        header = (
            f"                 Poisson (PPML) FE Regression Results                 \n"
            f"======================================================================\n"
            f"Dep. Variable:               {self.formula.split('~')[0].strip()}\n"
            f"Model:                       Poisson (PPML)\n"
            f"Absorbed FE:                 {fe_str}\n"
            f"No. Observations:            {self.nobs}\n"
            f"Df Residuals:                {self.df_resid}\n"
            f"Df Model:                    {self.df_model}\n"
            f"Std. Errors:                 {self.vcov_label}\n"
            f"Pseudo R-squared:          {self.pseudo_r2:.6f}\n"
            f"Deviance:                    {dev_str}\n"
            f"Log-pseudolikelihood:        {llf_str}\n"
            f"======================================================================\n"
        )
        tbl = stata_table(self.tidy(), "z").to_string(index=False)
        return (
            header + tbl +
            "\n======================================================================\n"
        )

    def margins(self) -> pd.DataFrame:
        """Average marginal effects on the count scale.

        For Poisson with ``mu_i = exp(x_i'b + a_i)``, the marginal effect of a
        continuous regressor ``x_j`` for observation ``i`` is
        ``b_j * mu_i``; the average marginal effect (AME) is
        ``b_j * mean(mu_i)``. The delta-method SE uses the coefficient vcov.
        """
        mu_bar = float(np.mean(self.fitted_values.values)) if len(self.fitted_values) else float("nan")
        beta = self.coefficients
        ame = beta.values * mu_bar
        ame_se = self.std_errors.values * mu_bar
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(ame_se > 0, ame / ame_se, np.nan)
        p = 2.0 * _stats.norm.sf(np.abs(z))
        crit = _stats.norm.ppf(0.975)
        df = pd.DataFrame({
            "term": beta.index,
            "estimate": ame,
            "std_error": ame_se,
            "statistic": z,
            "p_value": p,
            "conf_low": ame - crit * ame_se,
            "conf_high": ame + crit * ame_se,
        })
        df.index.name = None
        return df

    def vcov(self) -> pd.DataFrame:
        return self._cov

    def predict(self, newdata: pd.DataFrame | None = None) -> pd.Series:
        """Fitted conditional means ``mu_i = exp(x_i'b + a_i)``.

        In-sample only (``newdata=None``). Out-of-sample prediction with
        absorbed FE requires the estimated FE levels; not supported here.
        """
        if newdata is None:
            return self.fitted_values
        raise NotImplementedError(
            "poisson().predict(newdata=...) is not supported: absorbed fixed "
            "effects make out-of-sample prediction ill-defined for new FE "
            "levels. Call predict() with no arguments for in-sample fitted means."
        )

    def _isnan(self, v: float) -> bool:
        try:
            return bool(np.isnan(v))
        except (TypeError, ValueError):
            return True


class OrderedResult(BaseModel):
    """Result of an ordered logit / ordered probit regression.

    Immutable result with the uniform interface (``.tidy()``, ``.summary()``,
    ``.export()``, ``.vcov()``, ``.to_latex()`` / ``.to_html()``). Adds
    ``.cutpoints`` (the threshold parameters in Stata convention),
    ``.predict(type="class"|"probs")`` (predicted class / class probabilities),
    and ``.margins()`` (average marginal effects on ``P(Y = j)``).

    Notes
    -----
    Cutpoints are reported in **Stata convention**: cumulative, increasing
    thresholds ``cut1 < cut2 < ...`` with ``P(Y <= j) = F(cut_j - x'b)`` where
    ``F`` is the logistic or standard-normal CDF. R ``MASS::polr`` stores the
    same cumulative thresholds under ``zeta`` (identical sign to Stata's
    cutpoints); statsmodels ``OrderedModel`` internally stores them as
    ``[cut1, log(cut2 - cut1), log(cut3 - cut2), ...]`` and is transformed back
    to the Stata convention here. See ``methodology/limited/ordered.md``.
    """

    def __init__(
        self,
        *,
        formula: str,
        rhs_formula: str,
        nobs: int,
        df_resid: int,
        df_model: int,
        cov_type: str,
        distr: str,
        endog_name: str,
        categories: list[int],
        coefficients: pd.Series,
        cutpoints: pd.Series,
        std_errors: pd.Series,
        z_stats: pd.Series,
        p_values: pd.Series,
        conf_int: pd.DataFrame,
        llf: float,
        fitted_probs: pd.DataFrame,
        fitted_class: pd.Series,
        call: dict[str, Any],
        model_type: str,
        _cov: pd.DataFrame,
        _fit: Any = None,
        _params: Any = None,
    ) -> None:
        self.formula = formula
        self.rhs_formula = rhs_formula
        self.data_shape = (nobs, coefficients.shape[0])
        self.vcov_label = cov_type
        self.call = call
        self.timestamp = datetime.now()
        self.package_version = __version__

        self.nobs = nobs
        self.df_resid = df_resid
        self.df_model = df_model
        self.distr = distr
        self.endog_name = endog_name
        self.categories = categories
        self.coefficients = coefficients
        self.cutpoints = cutpoints
        self.std_errors = std_errors
        self.z_stats = z_stats
        self.p_values = p_values
        self.conf_int = conf_int
        self.llf = llf
        self.fitted_probs = fitted_probs
        self.fitted_class = fitted_class
        self.model_type = model_type
        self._cov = _cov
        self._fit = _fit
        self._params = _params

        self._freeze()

    def tidy(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "term": self.coefficients.index,
            "estimate": self.coefficients.values,
            "std_error": self.std_errors.values,
            "statistic": self.z_stats.values,
            "p_value": self.p_values.values,
            "conf_low": self.conf_int["lower"].values,
            "conf_high": self.conf_int["upper"].values,
        })
        df.index.name = None
        return df

    def summary(self) -> str:
        llf_str = f"{self.llf:.4f}" if self.llf is not None and not self._isnan(self.llf) else "N/A"
        model_label = "Ordered Logit" if self.distr == "logit" else "Ordered Probit"
        header = (
            f"                 {model_label} Regression Results                 \n"
            f"======================================================================\n"
            f"Dep. Variable:               {self.endog_name}\n"
            f"Model:                       {model_label}\n"
            f"No. Observations:            {self.nobs}\n"
            f"Df Residuals:                {self.df_resid}\n"
            f"Df Model:                    {self.df_model}\n"
            f"Std. Errors:                 {self.vcov_label}\n"
            f"Log-Likelihood:              {llf_str}\n"
            f"======================================================================\n"
        )
        tbl = stata_table(self.tidy(), "z").to_string(index=False)
        cut_tbl = "\nCutpoints (thresholds):\n" + self.cutpoints.to_string()
        return (
            header + tbl + cut_tbl +
            "\n======================================================================\n"
        )

    def margins(self) -> pd.DataFrame:
        """Average marginal effects of each regressor on ``P(Y = j)``.

        For ordered models the marginal effect of ``x_k`` on the probability of
        category ``j`` is ``d P(Y=j)/d x_k = -beta_k * [f_j - f_{j-1}]`` where
        ``f_j`` is the PDF of the latent error evaluated at the standardized
        threshold ``(cut_j - x'b)`` (with ``f_0 = f_J = 0``). The average
        marginal effect (AME) averages over observations. Computed from the
        fitted statsmodels ``OrderedModel`` at the polished parameters.
        """
        if self._fit is None or self._params is None:
            raise RuntimeError(
                "margins() requires the fitted statsmodels OrderedModel. "
                "This should not happen with the standard ologit()/oprobit() API."
            )
        model = self._fit
        params = self._params
        X = model.exog
        xb = X @ params[: X.shape[1]]
        thr = model.transform_threshold_params(params)[1:-1]  # cut1..cut_{J-1}
        J = len(self.categories)
        cats = self.categories
        # standardized thresholds relative to xb: z_j = cut_j - xb
        z = thr[None, :] - xb[:, None]  # (n, J-1)
        if self.distr == "logit":
            from scipy.stats import logistic as _log
            pdf = _log.pdf(z)        # f(cut_j - xb)
        else:
            from scipy.stats import norm as _norm
            pdf = _norm.pdf(z)
        # f_j = pdf of the latent error at (cut_j - xb), for j=1..J-1;
        # f_0 = f_J = 0. P(Y=j) = F(cut_j - xb) - F(cut_{j-1} - xb)
        # with cut_0 = -inf (F=0), cut_J = +inf (F=1). Hence
        # d P(Y=j)/d xb = f_{j-1} - f_j (f_0 = f_J = 0).
        f = np.zeros((xb.shape[0], J + 1))  # index 0..J, f_0=f_J=0
        f[:, 1:J] = pdf  # f_1..f_{J-1}
        beta = self.coefficients.values  # (k,)
        n, k = X.shape
        ame = np.zeros((k, J))
        for j in range(J):
            dPj_dxb = f[:, j] - f[:, j + 1]   # f_{j-1} - f_j
            contrib = dPj_dxb[:, None] * (-beta[None, :])  # (n, k); d xb/d x_k = beta_k
            ame[:, j] = contrib.mean(axis=0)
        rows = []
        for ki, name in enumerate(self.coefficients.index):
            for j, cval in enumerate(cats):
                rows.append({
                    "term": name,
                    "Category": cval,
                    "estimate": ame[ki, j],
                })
        return pd.DataFrame(rows)

    def vcov(self) -> pd.DataFrame:
        return self._cov

    def predict(
        self,
        newdata: pd.DataFrame | None = None,
        type: str = "probs",
    ) -> pd.DataFrame | pd.Series:
        """Predicted class probabilities or class labels.

        Parameters
        ----------
        newdata : pd.DataFrame, optional
            Out-of-sample covariates. If ``None``, returns the in-sample
            fitted probabilities / classes.
        type : {"probs", "class"}, default "probs"
            ``"probs"`` returns a ``DataFrame`` of per-category probabilities
            (columns = category labels). ``"class"`` returns the predicted
            category (argmax) as a ``Series``.

        Returns
        -------
        pandas.DataFrame or pandas.Series
        """
        if newdata is None:
            if type == "class":
                return self.fitted_class
            return self.fitted_probs
        if self._fit is None or self._params is None:
            raise RuntimeError(
                "predict(newdata=...) requires the fitted statsmodels OrderedModel."
            )
        from formulaic import Formula
        matrices = Formula(self.rhs_formula).get_model_matrix(newdata, na_action="drop")
        XX = matrices.rhs if hasattr(matrices, "rhs") else matrices
        XX = self._drop_omitted(XX)
        # OrderedModel supplies its own thresholds; drop any intercept column.
        intercept_cols = [c for c in XX.columns if str(c).strip() in ("Intercept", "const", "1")]
        if intercept_cols:
            XX = XX.drop(columns=intercept_cols)
        proba = self._fit.predict(self._params, exog=XX.values, which="prob")
        cols = [str(c) for c in self.categories]
        proba_df = pd.DataFrame(proba, index=XX.index, columns=cols)
        if type == "class":
            return pd.Series(
                np.array(self.categories)[np.argmax(proba, axis=1)],
                index=XX.index, name="predicted_class",
            )
        return proba_df

    def _isnan(self, v: float) -> bool:
        try:
            return bool(np.isnan(v))
        except (TypeError, ValueError):
            return True


class NegBinResult(BaseModel):
    """Result of a negative binomial regression (NB1 / NB2), pooled or FE.

    Immutable result with the uniform interface (``.tidy()``, ``.summary()``,
    ``.export()``, ``.vcov()``, ``.to_latex()`` / ``.to_html()``). Adds

    * ``.alpha()`` — the overdispersion parameter ``alpha`` (Stata ``e(alpha)``).
    * ``.lnalpha()`` — ``log(alpha)`` (Stata ``e(lnalpha)`` display).
    * ``.theta()`` — ``1 / alpha`` (R ``glm.nb`` / ``fenegbin`` ``theta`` /
      NB2 size parameter).
    * ``.irr()`` — incidence-rate ratios ``exp(beta)`` with delta-method SEs.
    * ``.margins()`` — average marginal effects on the count scale.
    * ``.predict()`` — fitted conditional means ``mu_i``.

    Coefficients, SEs, and z-stats are on the **log (index) scale**.

    Notes
    -----
    ``dispersion`` records which NB flavour was estimated:
    ``"const"`` (NB2, ``Var = mu + alpha*mu**2``) or ``"mean"`` (NB1,
    ``Var = mu*(1+alpha)``). ``vcov_backend`` rescales only the cluster/robust
    variance, identical to :class:`CountResult`. See
    ``methodology/limited/nbreg.md``.
    """

    def __init__(
        self,
        *,
        formula: str,
        rhs_formula: str,
        nobs: int,
        df_resid: int,
        df_model: int,
        cov_type: str,
        dispersion: str,
        coefficients: pd.Series,
        std_errors: pd.Series,
        z_stats: pd.Series,
        p_values: pd.Series,
        conf_int: pd.DataFrame,
        llf: float,
        deviance: float,
        pseudo_r2: float,
        alpha: float,
        n_absorbed: int,
        fixed_effects: list[str],
        fitted: pd.Series,
        call: dict[str, Any],
        vcov_backend: str,
        _cov: pd.DataFrame,
        _x_terms: list[str],
        _work: pd.DataFrame,
        _y: np.ndarray,
        _X: np.ndarray,
        _fe_groups: list[np.ndarray],
        _fe_effects: list[np.ndarray],
        _off: np.ndarray,
        _wts: np.ndarray,
        _has_fe: bool,
    ) -> None:
        self.formula = formula
        self.rhs_formula = rhs_formula
        self.data_shape = (nobs, coefficients.shape[0])
        self.vcov_label = cov_type
        self.call = call
        self.timestamp = datetime.now()
        self.package_version = __version__

        self.nobs = nobs
        self.df_resid = df_resid
        self.df_model = df_model
        self.dispersion = dispersion
        self.coefficients = coefficients
        self.std_errors = std_errors
        self.z_stats = z_stats
        self.p_values = p_values
        self.conf_int = conf_int
        self.llf = llf
        self.deviance = deviance
        self.pseudo_r2 = pseudo_r2
        self._alpha = float(alpha)
        self.n_absorbed = n_absorbed
        self.fixed_effects = fixed_effects
        self.fitted_values = fitted if fitted is not None else pd.Series(dtype=float)
        self.model_type = "negbin"
        self.vcov_backend = vcov_backend
        self._cov = _cov
        self._x_terms = _x_terms
        self._work = _work
        self._y = _y
        self._X = _X
        self._fe_groups = _fe_groups
        self._fe_effects = _fe_effects
        self._off = _off
        self._wts = _wts
        self._has_fe = _has_fe

        self._freeze()

    # -- overdispersion parameter crosswalk (rule 15) --
    def alpha(self) -> float:
        """Overdispersion ``alpha`` (Stata ``e(alpha)``)."""
        return self._alpha

    def lnalpha(self) -> float:
        """``log(alpha)`` (Stata ``e(lnalpha)`` display)."""
        return float(np.log(self._alpha))

    def theta(self) -> float:
        """NB2 size parameter ``theta = 1 / alpha`` (R ``glm.nb`` /
        ``fenegbin`` ``theta``). For NB1 this is still ``1 / alpha`` and is the
        Stata-equivalent ``theta`` conversion; R ``fenegbin`` is NB2-only."""
        return 1.0 / self._alpha

    def tidy(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "term": self.coefficients.index,
            "estimate": self.coefficients.values,
            "std_error": self.std_errors.values,
            "statistic": self.z_stats.values,
            "p_value": self.p_values.values,
            "conf_low": self.conf_int["lower"].values,
            "conf_high": self.conf_int["upper"].values,
        })
        df.index.name = None
        return df

    def irr(self) -> pd.DataFrame:
        """Incidence-rate ratios ``exp(beta)`` with delta-method SEs.

        Matches Stata ``nbreg, irr`` and ``poisson, irr``. SE is
        ``exp(beta) * SE(beta)``; CIs are exponentiated coefficient CIs.
        """
        beta = self.coefficients.values
        se = self.std_errors.values
        irr = np.exp(beta)
        irr_se = irr * se
        df = pd.DataFrame({
            "term": self.coefficients.index,
            "estimate": irr,
            "std_error": irr_se,
            "statistic": self.z_stats.values,
            "p_value": self.p_values.values,
            "conf_low": np.exp(self.conf_int["lower"].values),
            "conf_high": np.exp(self.conf_int["upper"].values),
        })
        df.index.name = None
        return df

    def summary(self) -> str:
        llf_str = f"{self.llf:.4f}" if self.llf is not None and not self._isnan(self.llf) else "N/A"
        dev_str = f"{self.deviance:.4f}" if self.deviance is not None and not self._isnan(self.deviance) else "N/A"
        fe_str = " + ".join(self.fixed_effects) if self.fixed_effects else "(none)"
        disp_label = "NB2 (Var = mu + alpha*mu^2)" if self.dispersion == "const" else "NB1 (Var = mu*(1+alpha))"
        header = (
            f"            Negative Binomial Regression Results            \n"
            f"======================================================================\n"
            f"Dep. Variable:               {self.formula.split('~')[0].strip()}\n"
            f"Model:                       NegBin ({self.dispersion})\n"
            f"Dispersion:                  {disp_label}\n"
            f"Absorbed FE:                 {fe_str}\n"
            f"No. Observations:            {self.nobs}\n"
            f"Df Residuals:                {self.df_resid}\n"
            f"Df Model:                    {self.df_model}\n"
            f"Std. Errors:                 {self.vcov_label}\n"
            f"alpha (overdisp):            {self._alpha:.6f}\n"
            f"ln(alpha):                   {self.lnalpha():.6f}\n"
            f"theta (1/alpha):             {self.theta():.6f}\n"
            f"Pseudo R-squared:          {self.pseudo_r2:.6f}\n"
            f"Deviance:                    {dev_str}\n"
            f"Log-likelihood:              {llf_str}\n"
            f"======================================================================\n"
        )
        tbl = stata_table(self.tidy(), "z").to_string(index=False)
        return (
            header + tbl +
            "\n======================================================================\n"
        )

    def margins(self) -> pd.DataFrame:
        """Average marginal effects on the count scale.

        For NB with ``mu_i = exp(x_i'b + a_i)``, the marginal effect of a
        continuous regressor ``x_j`` is ``b_j * mu_i``; the average marginal
        effect (AME) is ``b_j * mean(mu_i)``. Delta-method SE uses the vcov.
        """
        mu_bar = float(np.mean(self.fitted_values.values)) if len(self.fitted_values) else float("nan")
        beta = self.coefficients
        ame = beta.values * mu_bar
        ame_se = self.std_errors.values * mu_bar
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(ame_se > 0, ame / ame_se, np.nan)
        p = 2.0 * _stats.norm.sf(np.abs(z))
        crit = _stats.norm.ppf(0.975)
        df = pd.DataFrame({
            "term": beta.index,
            "estimate": ame,
            "std_error": ame_se,
            "statistic": z,
            "p_value": p,
            "conf_low": ame - crit * ame_se,
            "conf_high": ame + crit * ame_se,
        })
        df.index.name = None
        return df

    def vcov(self) -> pd.DataFrame:
        return self._cov

    def predict(self, newdata: pd.DataFrame | None = None) -> pd.Series:
        """Fitted conditional means ``mu_i = exp(x_i'b + a_i)`` (in-sample).

        Out-of-sample prediction with absorbed FE requires the estimated FE
        levels; not supported. Call predict() with no arguments for in-sample
        fitted means.
        """
        if newdata is None:
            return self.fitted_values
        raise NotImplementedError(
            "nbreg().predict(newdata=...) is not supported: absorbed fixed "
            "effects make out-of-sample prediction ill-defined for new FE "
            "levels. Call predict() with no arguments for in-sample fitted means."
        )

    def _isnan(self, v: float) -> bool:
        try:
            return bool(np.isnan(v))
        except (TypeError, ValueError):
            return True


class TobitResult(BaseModel):
    """Result of a Tobit (censored normal) maximum-likelihood regression.

    Immutable result with the uniform interface (``.tidy()``, ``.summary()``,
    ``.export()``, ``.vcov()``, ``.to_latex()`` / ``.to_html()``). Adds

    * ``.sigma`` — the estimated scale ``sigma`` of the latent normal error.
    * ``.log_scale`` — ``log(sigma)``; **this is the quantity Stata prints as
      ``Log(scale)``** in the ``tobit`` header (Stata does NOT print ``sigma``
      directly). OE reports both so users can cross-check against either tool.
    * ``.n_left`` / ``.n_right`` — counts of left- / right-censored observations.
    * ``.predict(type=...)`` — ``"ystar"`` (``E[y* | x]`` latent), ``"y"``
      (``E[y | x]`` observed, censoring-aware), ``"pr_gt0"`` (``P(y > left | x)``).
    * ``.margins()`` — average marginal effects of each regressor on ``E[y | x]``
      (the observed-outcome scale, the quantity Stata ``margins`` reports).

    The reported ``coefficients`` / ``std_errors`` / ``tidy`` table cover the
    **regressors only** (Stata convention: ``sigma`` is printed in the header,
    not in the coefficient table). The full ``(k+1)`` covariance including the
    ``sigma`` row is available via ``.vcov(full=True)``.

    Notes
    -----
    ``statsmodels`` 0.14.6 has no Tobit model; this result is produced by a
    hand-rolled censored-normal MLE in ``verimetrics.models.limited.tobit``.
    OIM (``nonrobust``) SEs come from the analytic Hessian; robust/cluster SEs
    use a numerical-score sandwich. See ``methodology/limited/tobit.md``.
    """

    def __init__(
        self,
        *,
        formula: str,
        rhs_formula: str,
        nobs: int,
        df_resid: int,
        df_model: int,
        cov_type: str,
        coefficients: pd.Series,
        std_errors: pd.Series,
        z_stats: pd.Series,
        p_values: pd.Series,
        conf_int: pd.DataFrame,
        sigma: float,
        log_scale: float,
        llf: float,
        n_left: int,
        n_right: int,
        left: float,
        right: float,
        fitted_ystar: pd.Series,
        fitted_y: pd.Series,
        fitted_pr: pd.Series,
        call: dict[str, Any],
        _cov: pd.DataFrame,
        _params: np.ndarray,
        _X: np.ndarray,
        _y: np.ndarray,
        _names: list[str],
    ) -> None:
        self.formula = formula
        self.rhs_formula = rhs_formula
        self.data_shape = (nobs, coefficients.shape[0] + 1)
        self.vcov_label = cov_type
        self.call = call
        self.timestamp = datetime.now()
        self.package_version = __version__

        self.nobs = nobs
        self.df_resid = df_resid
        self.df_model = df_model
        self.coefficients = coefficients
        self.std_errors = std_errors
        self.z_stats = z_stats
        self.p_values = p_values
        self.conf_int = conf_int
        self.sigma = float(sigma)
        self.log_scale = float(log_scale)
        self.llf = float(llf)
        self.n_left = int(n_left)
        self.n_right = int(n_right)
        self.left = float(left)
        self.right = float(right)
        self.model_type = "tobit"
        self.fitted_ystar = fitted_ystar
        self.fitted_y = fitted_y
        self.fitted_pr = fitted_pr
        self._cov = _cov
        self._params = _params
        self._X = _X
        self._y = _y
        self._names = _names

        self._freeze()

    def tidy(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "term": self.coefficients.index,
            "estimate": self.coefficients.values,
            "std_error": self.std_errors.values,
            "statistic": self.z_stats.values,
            "p_value": self.p_values.values,
            "conf_low": self.conf_int["lower"].values,
            "conf_high": self.conf_int["upper"].values,
        })
        df.index.name = None
        return df

    def summary(self) -> str:
        llf_str = f"{self.llf:.4f}" if not self._isnan(self.llf) else "N/A"
        left_str = f"{self.left:g}" if np.isfinite(self.left) else "-inf"
        right_str = f"{self.right:g}" if np.isfinite(self.right) else "+inf"
        header = (
            f"                       Tobit Regression Results                       \n"
            f"======================================================================\n"
            f"Dep. Variable:               {self.formula.split('~')[0].strip()}\n"
            f"Model:                       Tobit (censored normal MLE)\n"
            f"No. Observations:            {self.nobs}\n"
            f"Left censoring limit:        {left_str}\n"
            f"Right censoring limit:       {right_str}\n"
            f"Left-censored obs:           {self.n_left}\n"
            f"Right-censored obs:          {self.n_right}\n"
            f"Df Residuals:                {self.df_resid}\n"
            f"Df Model:                    {self.df_model}\n"
            f"Std. Errors:                 {self.vcov_label}\n"
            f"Log-Likelihood:              {llf_str}\n"
            f"Log(scale):                  {self.log_scale:.6f}\n"
            f"sigma:                       {self.sigma:.6f}\n"
            f"======================================================================\n"
        )
        tbl = stata_table(self.tidy(), "z").to_string(index=False)
        return (
            header + tbl +
            "\n======================================================================\n"
        )

    def margins(self) -> pd.DataFrame:
        """Average marginal effects on ``E[y | x]`` (observed-outcome scale).

        For Tobit, the marginal effect of ``x_k`` on the expected *observed*
        outcome is ``d E[y|x]/d x_k = beta_k * P(y > left | x)`` (the
        latent coefficient scaled by the probability of being uncensored).
        This is the quantity Stata ``margins`` reports for a censored ``tobit``.
        The delta-method SE uses the coefficient vcov (regressor block).
        """
        beta = self.coefficients.values
        pr = self.fitted_pr.values  # P(y > left)
        ame = beta * pr.mean()
        # delta-method: var = g' V g with g_k = pr_mean * e_k (beta only)
        cov_reg = np.asarray(
            self._cov.loc[self._names, self._names].values, dtype=float
        )
        ame_var = (pr.mean() ** 2) * np.diag(cov_reg)
        ame_se = np.sqrt(np.maximum(ame_var, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(ame_se > 0, ame / ame_se, np.nan)
        p = 2.0 * _stats.norm.sf(np.abs(z))
        crit = _stats.norm.ppf(0.975)
        df = pd.DataFrame({
            "term": self.coefficients.index,
            "estimate": ame,
            "std_error": ame_se,
            "statistic": z,
            "p_value": p,
            "conf_low": ame - crit * ame_se,
            "conf_high": ame + crit * ame_se,
        })
        df.index.name = None
        return df

    def vcov(self, full: bool = False) -> pd.DataFrame:
        """Covariance matrix.

        Parameters
        ----------
        full : bool, default False
            If ``True``, return the full ``(k+1) x (k+1)`` matrix including the
            ``sigma`` row/column. If ``False`` (default), return only the
            regressor block (Stata ``tobit`` coefficient-table convention).
        """
        if full:
            return self._cov
        return self._cov.loc[self._names, self._names]

    def predict(
        self,
        newdata: pd.DataFrame | None = None,
        type: str = "y",
    ) -> pd.Series | pd.DataFrame:
        """Predicted quantities for Tobit.

        Parameters
        ----------
        newdata : pd.DataFrame, optional
            Out-of-sample covariates. If ``None``, returns in-sample fitted
            values.
        type : {"y", "ystar", "pr_gt0"}, default "y"
            - ``"y"``      : ``E[y | x]`` observed, censoring-aware outcome.
            - ``"ystar"``  : ``E[y* | x] = x'b`` latent linear predictor.
            - ``"pr_gt0"`` : ``P(y > left | x)`` probability uncensored.

        Returns
        -------
        pandas.Series
        """
        if newdata is None:
            if type == "ystar":
                return self.fitted_ystar
            if type == "pr_gt0":
                return self.fitted_pr
            return self.fitted_y

        from formulaic import Formula
        matrices = Formula(self.rhs_formula).get_model_matrix(newdata, na_action="drop")
        XX = matrices.rhs if hasattr(matrices, "rhs") else matrices
        XX = self._drop_omitted(XX)
        Xv = XX.values.astype(float)
        beta = self.coefficients.values
        sigma = self.sigma
        xb = Xv @ beta
        n = Xv.shape[0]
        left_lim = self.left
        right_lim = self.right

        lam_L = np.zeros(n)
        lam_R = np.zeros(n)
        if np.isfinite(left_lim):
            zL = (left_lim - xb) / sigma
            lam_L = _tobit_inv_mills(zL)
        if np.isfinite(right_lim):
            zR = (right_lim - xb) / sigma
            lam_R = _tobit_inv_mills(-zR)  # E[u|u<zR] uses upper-tail lambda
        e_y = xb + sigma * (lam_L - lam_R)
        pr_gt0 = np.ones(n)
        if np.isfinite(left_lim):
            from scipy.stats import norm as _norm
            pr_gt0 = 1.0 - _norm.cdf((left_lim - xb) / sigma)

        if type == "ystar":
            return pd.Series(xb, index=XX.index, name="predicted_ystar")
        if type == "pr_gt0":
            return pd.Series(pr_gt0, index=XX.index, name="predicted_pr_gt0")
        return pd.Series(e_y, index=XX.index, name="predicted_y")

    def _isnan(self, v: float) -> bool:
        try:
            return bool(np.isnan(v))
        except (TypeError, ValueError):
            return True


def _tobit_inv_mills(z: np.ndarray) -> np.ndarray:
    """Inverse Mills ratio ``phi(z) / Phi(z)`` with safe clipping."""
    z = np.asarray(z, dtype=float)
    from scipy.stats import norm as _norm
    pdf = _norm.pdf(z)
    cdf = _norm.cdf(z)
    denom = np.clip(cdf, 1e-300, None)
    return pdf / denom


class OaxacaResult(BaseModel):
    """Result of an Oaxaca-Blinder (or Neumark) wage-gap decomposition.

    Immutable result with the uniform interface (``.tidy()``, ``.summary()``,
    ``.export()``, ``.to_latex()`` / ``.to_html()``).  Decomposes a mean
    outcome gap between two groups into an ``explained`` part (endowments) and
    an ``unexplained`` part (coefficients / treatment), with the overall total
    and gap stored as scalars.

    **Stata** ``oaxaca`` **→ verimetrics naming**:

    ================== ==================== ==========================
    Stata ``e(b)``     OE attribute         Applies to
    ================== ==================== ==========================
    ``gap``            ``.total_gap``       all variants
    ``explained``      ``.explained``       two-fold
    ``unexplained``    ``.unexplained``     two-fold
    ``endowment``      ``.explained``       three-fold
    ``coefficients``   ``.unexplained``     three-fold
    ``interaction``    ``.interaction``     three-fold
    ================== ==================== ==========================

    In three-fold mode, ``.explained`` is the endowment effect and
    ``.unexplained`` is the coefficient effect — *not* the two-fold
    meaning of those terms.  ``.interaction`` is zero in two-fold mode.
    """
    def __init__(
        self,
        *,
        formula: str,
        nobs: int,
        n_params: int,
        cov_type: str,
        explained: float,
        unexplained: float,
        interaction: float | None,
        total_gap: float,
        decomposition_type: str,
        by_groups: tuple[str, str],
        std: pd.Series | None,
        call: dict[str, Any],
        variable_detail: pd.DataFrame | None = None,
    ) -> None:
        self.formula = formula
        self.data_shape = (nobs, n_params)
        self.vcov_label = cov_type
        self.call = call
        self.timestamp = datetime.now()
        self.package_version = __version__

        self.nobs = nobs
        self.explained = explained
        self.unexplained = unexplained
        self.interaction = interaction if interaction is not None else 0.0
        self.total_gap = total_gap
        self.type = decomposition_type
        self.by_groups = by_groups
        self.std = std
        self.variable_detail = variable_detail if variable_detail is not None else pd.DataFrame()

        self._freeze()

    def tidy(self, detail: bool = False) -> pd.DataFrame:
        """Decomposition table in the standard tidy columns.

        ``term`` names the component (``explained``, ``unexplained``, ...,
        ``total_gap``).  ``std_error`` and the columns built from it are
        filled when the decomposition was bootstrapped (``reps=``) and are
        NaN otherwise.  ``detail=True`` returns the per-variable
        contributions, one row per regressor.
        """
        if detail and not self.variable_detail.empty:
            return self.variable_detail
        if self.type == "two-fold":
            terms = ["explained", "unexplained", "total_gap"]
            est = [self.explained, self.unexplained, self.total_gap]
        else:
            terms = ["endowment", "coefficients", "interaction", "total_gap"]
            est = [self.explained, self.unexplained, self.interaction, self.total_gap]
        est_arr = np.asarray(est, dtype=float)
        se_arr = np.full(len(terms), np.nan)
        if self.std is not None:
            # Match by label: statsmodels returns the two-fold SEs as
            # [unexplained, explained], the reverse of the table order.
            by_label = {str(k).lower(): float(v) for k, v in pd.Series(self.std).items()}
            for i, name in enumerate(terms):
                if name in by_label:
                    se_arr[i] = by_label[name]
        with np.errstate(divide="ignore", invalid="ignore"):
            stat = est_arr / se_arr
        z = float(_stats.norm.ppf(0.975))
        return pd.DataFrame({
            "term": terms,
            "estimate": est_arr,
            "std_error": se_arr,
            "statistic": stat,
            "p_value": 2 * _stats.norm.sf(np.abs(stat)),
            "conf_low": est_arr - z * se_arr,
            "conf_high": est_arr + z * se_arr,
        })

    def summary(self) -> str:
        header = (
            f"                     Oaxaca-Blinder Decomposition                        \n"
            f"======================================================================\n"
            f"Formula:                    {self.formula}\n"
            f"No. Observations:           {self.nobs}\n"
            f"Groups:                     {self.by_groups[0]} vs {self.by_groups[1]}\n"
            f"Type:                       {self.type}\n"
            f"======================================================================\n"
        )
        labels = {
            "explained": "Explained", "unexplained": "Unexplained",
            "endowment": "Endowment", "coefficients": "Coefficients",
            "interaction": "Interaction", "total_gap": "Total Gap",
        }
        tab = self.tidy()[["term", "estimate", "std_error"]].copy()
        tab["term"] = tab["term"].map(labels)
        tab = tab.rename(columns={"term": "Component", "estimate": "Effect", "std_error": "Std Err"})
        if self.std is None:
            tab = tab.drop(columns="Std Err")
        tbl = tab.to_string(index=False)
        return header + tbl + "\n======================================================================\n"


class MultinomialResult(BaseModel):
    """Result of a multinomial logit (MNLogit) regression.

    Immutable result with the uniform interface (``.tidy()``, ``.summary()``,
    ``.export()``, ``.vcov()``, ``.to_latex()`` / ``.to_html()``).  Adds
    ``.margins()`` (average marginal effects per outcome category) and
    ``.predict()`` (fitted per-category probabilities).

    Shape conventions (deliberately different from the binary ``BinaryResult``):

    * ``coefficients`` / ``std_errors`` / ``z_stats`` / ``p_values`` are
      ``(category, variable)`` :class:`~pandas.DataFrame` objects: rows are the
      **non-baseline** outcome categories, columns are the regressors.  This is
      the natural layout because a multinomial logit is one logistic regression
      *per non-baseline outcome* (exactly how Stata prints ``mlogit`` equation
      blocks), and it keeps each outcome's coefficients inspectable on their
      own.
    * ``conf_int`` is a :class:`~pandas.DataFrame` with a ``(category, variable)``
      :class:`~pandas.MultiIndex` and ``lower`` / ``upper`` columns.
    * ``.vcov()`` returns the full ``(p*(K-1), p*(K-1))`` covariance matrix with a
      ``(category, variable)`` :class:`~pandas.MultiIndex` (category-major,
      matching ``coefficients.values.flatten()``).
    * ``.predict()`` returns an ``(n, K)`` :class:`~pandas.DataFrame` of per-category
      probabilities (columns = all outcome labels).
    * ``.margins()`` returns a ``dict`` keyed by outcome-category label, each
      value a tidy ``pd.DataFrame`` of average marginal effects for that outcome
      (the baseline category's AME is the negative row-sum of the others — a real
      identity of multinomial AMEs, verified numerically at fit time).
    """

    def __init__(
        self,
        *,
        formula: str,
        rhs_formula: str,
        nobs: int,
        df_resid: int,
        df_model: int,
        cov_type: str,
        categories: list,
        base_category: Any,
        non_base_categories: list,
        variable_names: list[str],
        coefficients: pd.DataFrame,
        std_errors: pd.DataFrame,
        z_stats: pd.DataFrame,
        p_values: pd.DataFrame,
        conf_int: pd.DataFrame,
        llf: float,
        aic: float,
        bic: float,
        pseudo_r2: float,
        fitted: pd.DataFrame,
        call: dict[str, Any],
        _fit: Any = None,
    ) -> None:
        self.formula = formula
        self.rhs_formula = rhs_formula
        self.data_shape = (nobs, coefficients.size)
        self.vcov_label = cov_type
        self.call = call
        self.timestamp = datetime.now()
        self.package_version = __version__

        self.nobs = nobs
        self.df_resid = df_resid
        self.df_model = df_model
        self.categories = list(categories)
        self.base_category = base_category
        self.non_base_categories = list(non_base_categories)
        self.variable_names = list(variable_names)
        self.coefficients = coefficients
        self.std_errors = std_errors
        self.z_stats = z_stats
        self.p_values = p_values
        self.conf_int = conf_int
        self.llf = llf
        self.aic = aic
        self.bic = bic
        self.pseudo_r2 = pseudo_r2
        self.fitted_values = fitted if fitted is not None else pd.DataFrame()
        self._fit = _fit

        self._freeze()

    # ── helpers ──────────────────────────────────────────────────────

    def _tidy_frame(
        self,
        coef: pd.DataFrame,
        se: pd.DataFrame,
        z: pd.DataFrame,
        p: pd.DataFrame,
        ci: pd.DataFrame,
    ) -> pd.DataFrame:
        rows = []
        for cat in coef.index:
            for var in coef.columns:
                rows.append(
                    {
                        "outcome": cat,
                        "term": var,
                        "estimate": coef.loc[cat, var],
                        "std_error": se.loc[cat, var],
                        "statistic": z.loc[cat, var],
                        "p_value": p.loc[cat, var],
                        "conf_low": ci.loc[(cat, var), "lower"],
                        "conf_high": ci.loc[(cat, var), "upper"],
                    }
                )
        df = pd.DataFrame(rows)
        df.index.name = None
        return df

    # ── abstract interface ───────────────────────────────────────────

    def tidy(self) -> pd.DataFrame:
        return self._tidy_frame(
            self.coefficients, self.std_errors, self.z_stats,
            self.p_values, self.conf_int,
        )

    def summary(self) -> str:
        llf_str = f"{self.llf:.3f}" if self.llf is not None and not self._isnan(self.llf) else "N/A"
        aic_str = f"{self.aic:.2f}" if self.aic is not None and not self._isnan(self.aic) else "N/A"
        bic_str = f"{self.bic:.2f}" if self.bic is not None and not self._isnan(self.bic) else "N/A"
        header = (
            f"                  Multinomial Logit Regression Results                  \n"
            f"======================================================================\n"
            f"Dep. Variable:               {self.formula.split('~')[0].strip()}\n"
            f"Model:                       MNLogit (multinomial logit)\n"
            f"No. Observations:            {self.nobs}\n"
            f"Df Residuals:                {self.df_resid}\n"
            f"Df Model:                    {self.df_model}\n"
            f"Base Outcome:                {self.base_category}\n"
            f"Outcomes (non-base):         {', '.join(str(c) for c in self.non_base_categories)}\n"
            f"Pseudo R-squared:          {self.pseudo_r2:.6f}\n"
            f"Log-Likelihood:              {llf_str}\n"
            f"AIC:                         {aic_str}\n"
            f"BIC:                         {bic_str}\n"
            f"Covariance Type:             {self.vcov_label}\n"
            f"======================================================================\n"
        )
        tbl = stata_table(self.tidy(), "z").to_string(index=False) + self._omitted_note()
        return header + tbl + "\n======================================================================\n"

    # ── optional stubs (reused) ──────────────────────────────────────

    def vcov(self) -> pd.DataFrame:
        if self._fit is None:
            raise RuntimeError("vcov() requires a fitted statsmodels result.")
        cov = np.asarray(self._fit.cov_params(), dtype=float)
        idx = pd.MultiIndex.from_product(
            [self.non_base_categories, self.variable_names]
        )
        return pd.DataFrame(cov, index=idx, columns=idx)

    def predict(self, newdata: pd.DataFrame | None = None, proba: bool = True) -> pd.DataFrame:
        if newdata is None:
            if not proba:
                raise SpecificationError(
                    "MultinomialResult.predict() with proba=False is unsupported: "
                    "there is no single 'predicted class' Series contract; pass "
                    "proba=True to get the (n, K) probability DataFrame."
                )
            return self.fitted_values
        if self._fit is None:
            raise RuntimeError("predict(newdata=...) requires a fitted statsmodels result.")
        from formulaic import Formula
        matrices = Formula(self.rhs_formula).get_model_matrix(newdata, na_action="drop")
        XX = matrices.rhs if hasattr(matrices, "rhs") else matrices
        XX = self._drop_omitted(XX)
        proba_arr = self._fit.predict(XX.values)
        return pd.DataFrame(
            proba_arr,
            index=XX.index,
            columns=[str(c) for c in self.categories],
        )

    def margins(self) -> dict:
        """Average marginal effects per outcome category.

        Returns a ``dict`` mapping each outcome-category label to a tidy
        ``pd.DataFrame`` (columns: ``Variable``, ``dy/dx``, ``Std Err``, ``z``,
        ``P>|z|``, ``0.025``, ``0.975``).  The baseline category's AME is **also
        included** (it is part of ``statsmodels`` ``get_margeff``'s output, which
        returns a ``(n_regressors, K)`` array — regressors (minus the constant) by
        *all* outcome categories, including the base).

        .. note::
           This method deliberately returns a ``dict`` of DataFrames rather than
           the library's usual single tidy DataFrame.  This is an intentional
           exception to the project's single-DataFrame convention, made because
           multinomial AMEs are inherently structured **per outcome category**:
           there are ``K`` separate outcome-specific effect sets (one per
           category), not a single shared set of effects.  Returning a dict keeps
           each outcome's AMEs keyed by category label and avoids collapsing ``K``
           distinct effect vectors into an ambiguous one-frame layout.

        As an internal consistency check, the baseline category's AME equals the
        negative sum of the other categories' AMEs — a real identity of
        multinomial AMEs (they sum to zero across categories for each regressor).
        This identity is asserted in the parity tests rather than assumed.

        The underlying engine is ``statsmodels`` ``MNLogitResults.get_margeff``,
        which propagates the fit's own covariance type (robust / clustered).

        .. warning::
           ``.margins()`` has only been validated for models with a constant
           (intercept) and plain numeric regressors.  It is **not yet validated
           for categorical-regressor expansion or no-intercept specifications**;
           ``get_margeff``'s regressor layout can change shape in those cases and
           the shape assertion below will fire rather than silently misaligning
           columns.
        """
        if self._fit is None:
            raise RuntimeError("margins() requires a fitted statsmodels result.")

        me = self._fit.get_margeff(at="overall")
        margeff = np.asarray(me.margeff, dtype=float)        # (n_reg, K) reg x outcome
        margeff_se = np.asarray(me.margeff_se, dtype=float)  # (n_reg, K)
        margeff_t = np.asarray(me.tvalues, dtype=float)      # (n_reg, K)
        margeff_p = np.asarray(me.pvalues, dtype=float)      # (n_reg, K)
        margeff_ci = np.asarray(me.conf_int(), dtype=float)  # (n_reg, 2, K)

        # get_margeff drops the constant; its regressor order matches the model's
        # exog names minus the intercept.
        reg_names = [v for v in self.variable_names if v != "Intercept"]
        if len(reg_names) == 0:
            reg_names = list(self.variable_names)
        K = len(self.categories)
        expected_shape = (len(reg_names), K)
        if margeff.shape != expected_shape:
            raise RuntimeError(
                f"get_margeff shape {margeff.shape} does not match expected "
                f"regressor/category count {expected_shape} (regressors = "
                f"{len(reg_names)} exog minus intercept, categories = {K}) — "
                f"statsmodels version mismatch or unsupported model structure "
                f"(e.g. categorical-regressor expansion or no-intercept "
                f"specification), which margins() does not yet validate."
            )

        result: dict = {}
        for k in range(K):
            cat = self.categories[k]
            rows = []
            for j, v in enumerate(reg_names):
                rows.append(
                    {
                        "term": v,
                        "estimate": float(margeff[j, k]),
                        "std_error": float(margeff_se[j, k]),
                        "statistic": float(margeff_t[j, k]),
                        "p_value": float(margeff_p[j, k]),
                        "conf_low": float(margeff_ci[j, 0, k]),
                        "conf_high": float(margeff_ci[j, 1, k]),
                    }
                )
            result[cat] = pd.DataFrame(rows)
        return result

    def _isnan(self, v: float) -> bool:
        try:
            return bool(np.isnan(v))
        except (TypeError, ValueError):
            return True


class SynthResult(BaseModel):
    """Result of a synthetic control (Abadie-Diamond-Hainmueller) estimation.

    Immutable result with the uniform interface (``.tidy()``, ``.summary()``,
    ``.export()``, immutability). This is the **core point estimator only**:
    it fits the donor weights ``W`` and predictor weights ``V`` and reports the
    synthetic-counterfactual gap path. Placebo-in-space / placebo-in-time
    inference, ``plot()``, and ``predict()`` are intentionally out of scope for
    this pass and raise ``NotImplementedError`` if called.

    Shape conventions (all public outputs are named pandas objects, never raw
    numpy arrays):

    * ``weights`` — ``pd.Series`` of fitted donor weights, indexed by donor
      unit id (the coefficient-analog of the estimator).
    * ``predictor_weights`` — ``pd.Series`` of fitted predictor weights ``V``,
      indexed by predictor name (one per predictor used in the optimization).
    * ``pre_mspe`` / ``post_mspe`` — pre- and post-treatment mean squared
      prediction error of the outcome (the ADH fit-quality diagnostics).
    * ``gap_path`` — ``pd.DataFrame`` indexed by time period, spanning both pre
      and post periods, with columns ``treated``, ``synthetic``, and ``gap``.
      Exposed so the later placebo pass can reuse the counterfactual directly.

    Convergence diagnostics are surfaced straight from the nested
    :func:`scipy.optimize.minimize` (SLSQP) ``OptimizeResult`` objects — ``V``
    (outer predictor-weight loop) and ``W`` (inner donor-weight QP) — with no
    invented fields.
    """

    def __init__(
        self,
        *,
        formula: str,
        outcome: str,
        treated_unit: Any,
        donor_pool: list,
        entity: str,
        time: str,
        pre_period: Any,
        post_period: Any,
        predictors: Any,
        weights: pd.Series,
        predictor_weights: pd.Series,
        predictor_names: list[str],
        pre_mspe: float,
        post_mspe: float,
        gap_path: pd.DataFrame,
        n_donors: int,
        n_pre_periods: int,
        n_post_periods: int,
        v_success: bool,
        v_loss: float,
        v_nit: int,
        v_nfev: int,
        v_message: str,
        w_success: bool,
        w_loss: float,
        w_nit: int,
        w_nfev: int,
        w_message: str,
        call: dict[str, Any],
    ) -> None:
        self.formula = formula
        self.data_shape = (len(weights) + 1, len(predictor_names))
        self.vcov_label = "synthetic control"
        self.call = call
        self.timestamp = datetime.now()
        self.package_version = __version__

        self.outcome = outcome
        self.treated_unit = treated_unit
        self.donor_pool = list(donor_pool)
        self.entity = entity
        self.time = time
        self.pre_period = pre_period
        self.post_period = post_period
        # Original `predictors` argument (None for the default outcome-path
        # predictors, or the list of predictor column names).  Stored so a
        # placebo-in-space / placebo-in-time pass can reconstruct each
        # placebo call from the result alone without the caller re-specifying
        # it.  This is the one fit-config field the original SynthResult did
        # not carry (predictor_weights is intentionally NOT reused: ADH
        # placebo re-fits V per placebo unit).
        self.predictors = None if predictors is None else list(predictors)
        self.weights = weights
        self.predictor_weights = predictor_weights
        self.predictor_names = list(predictor_names)
        self.pre_mspe = float(pre_mspe)
        self.post_mspe = float(post_mspe)
        self.gap_path = gap_path
        self.n_donors = int(n_donors)
        self.n_pre_periods = int(n_pre_periods)
        self.n_post_periods = int(n_post_periods)

        # Convergence diagnostics straight from scipy.optimize.minimize.
        self.v_success = bool(v_success)
        self.v_loss = float(v_loss)
        self.v_nit = int(v_nit)
        self.v_nfev = int(v_nfev)
        self.v_message = str(v_message)
        self.w_success = bool(w_success)
        self.w_loss = float(w_loss)
        self.w_nit = int(w_nit)
        self.w_nfev = int(w_nfev)
        self.w_message = str(w_message)

        self._freeze()

    def tidy(self) -> pd.DataFrame:
        """Donor weights table, one row per donor unit (R-broom style)."""
        df = pd.DataFrame({
            "donor": self.weights.index,
            "weight": self.weights.values,
        })
        df.index.name = None
        return df

    def summary(self) -> str:
        """Pretty-printed terminal summary of the synthetic-control fit."""
        header = (
            f"                 Synthetic Control (ADH) Results                       \n"
            f"======================================================================\n"
            f"Outcome:                    {self.outcome}\n"
            f"Treated unit:               {self.treated_unit}\n"
            f"Donor pool size:            {self.n_donors}\n"
            f"Entity / Time columns:      {self.entity} / {self.time}\n"
            f"Pre period (last):          {self.pre_period}  ({self.n_pre_periods} pre periods)\n"
            f"Post period (first):        {self.post_period}  ({self.n_post_periods} post periods)\n"
            f"Pre-treatment MSPE:         {self.pre_mspe:.6e}\n"
            f"Post-treatment MSPE:        {self.post_mspe:.6e}\n"
            f"----------------------------------------------------------------------\n"
        )
        w = self.weights.sort_values(ascending=False)
        top_w = w.head(10)
        wtbl = "\n".join(f"  {idx!s:<14} {val:8.4f}" for idx, val in top_w.items())
        v = self.predictor_weights.sort_values(ascending=False)
        top_v = v.head(10)
        vtbl = "\n".join(f"  {idx!s:<22} {val:8.4f}" for idx, val in top_v.items())
        conv = (
            f"V-optim converged:         {self.v_success} "
            f"(loss={self.v_loss:.6e}, nit={self.v_nit}, nfev={self.v_nfev})\n"
            f"W-solve converged:          {self.w_success} "
            f"(loss={self.w_loss:.6e}, nit={self.w_nit}, nfev={self.w_nfev})\n"
        )
        return (
            header
            + "Top donor weights:\n"
            + wtbl
            + "\n\nTop predictor weights:\n"
            + vtbl
            + "\n\n"
            + conv
            + "======================================================================\n"
        )

    def vcov(self) -> pd.DataFrame:
        """Not available for synthetic control in this pass.

        Synth inference (placebo-in-space / placebo-in-time) is a separate,
        later scoped task; the point estimate carries no covariance matrix.
        """
        raise NotImplementedError(
            "SynthResult.vcov() is not available in this pass: synthetic control "
            "inference (placebo-in-space / placebo-in-time) is a separate, later "
            "scoped task. The point-estimator result carries no covariance matrix."
        )

    def placebo_space(self, data: pd.DataFrame, **kwargs: Any) -> "PlaceboSpaceResult":
        """Placebo-in-space permutation inference on this fit.

        Thin delegate to :func:`verimetrics.models.causal.placebo.placebo_space`;
        the caller supplies the full panel ``data`` (the result carries the rest
        of the fit configuration).  See that function for the ADH permutation
        convention and the ``exclude_pre_mspe_multiple`` parameter.
        """
        from verimetrics.models.causal.placebo import placebo_space

        return placebo_space(self, data, **kwargs)

    def placebo_time(self, data: pd.DataFrame, **kwargs: Any) -> "PlaceboTimeResult":
        """Placebo-in-time permutation inference on this fit.

        Thin delegate to :func:`verimetrics.models.causal.placebo.placebo_time`;
        the caller supplies the full panel ``data`` (the result carries the rest
        of the fit configuration).  See that function for the ADH permutation
        convention and the ``exclude_pre_mspe_multiple`` parameter.
        """
        from verimetrics.models.causal.placebo import placebo_time

        return placebo_time(self, data, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable dict; extends the base payload with synth fit fields."""
        d = super().to_dict()
        d["outcome"] = self.outcome
        d["treated_unit"] = self.treated_unit
        d["donor_pool"] = list(self.donor_pool)
        d["entity"] = self.entity
        d["time"] = self.time
        d["pre_period"] = self.pre_period
        d["post_period"] = self.post_period
        d["predictors"] = (
            None if self.predictors is None else list(self.predictors)
        )
        d["weights"] = {str(k): float(v) for k, v in self.weights.items()}
        d["predictor_weights"] = {
            str(k): float(v) for k, v in self.predictor_weights.items()
        }
        d["pre_mspe"] = self.pre_mspe
        d["post_mspe"] = self.post_mspe
        d["n_donors"] = self.n_donors
        d["n_pre_periods"] = self.n_pre_periods
        d["n_post_periods"] = self.n_post_periods
        d["gap_path"] = {
            str(t): {
                "treated": float(self.gap_path.loc[t, "treated"]),
                "synthetic": float(self.gap_path.loc[t, "synthetic"]),
                "gap": float(self.gap_path.loc[t, "gap"]),
            }
            for t in self.gap_path.index
        }
        d["convergence"] = {
            "v": {
                "success": self.v_success,
                "loss": self.v_loss,
                "nit": self.v_nit,
                "nfev": self.v_nfev,
                "message": self.v_message,
            },
            "w": {
                "success": self.w_success,
                "loss": self.w_loss,
                "nit": self.w_nit,
                "nfev": self.w_nfev,
                "message": self.w_message,
            },
        }
        return d