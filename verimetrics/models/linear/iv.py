from __future__ import annotations

from datetime import datetime
from typing import Any, cast

import numpy as np
import pandas as pd

from verimetrics._version import __version__
from verimetrics.core.call_capture import capture_call as _capture_call
from verimetrics.core.cov import multiway_cluster_cov, newey_west_cov, white_cov
from verimetrics.core.convention import resolve_convention, stamp_convention
from verimetrics.core.vcov import resolve_vcov, stamp_vcov
from verimetrics.core.meta import stamp_omitted, stamp_sample
from verimetrics._internal import errors
from verimetrics._internal import pyfixest_compat as _pfc
from verimetrics._internal.errors import VcovTypeNotSupportedError
from verimetrics.core.base import BaseModel
from verimetrics.core.cov_type import validate_cov_type

import warnings as _warnings
from verimetrics.core.tidy import stata_table
from verimetrics._internal.collinear import (
    check_collinear_arg,
    find_collinear,
    report_omitted,
    report_omitted_instruments,
    triangular_factor,
)
from verimetrics.errors import CollinearityError, ConventionWarning, DataError, RowsDroppedWarning, SpecificationError
from verimetrics._internal.formula import WEIGHTS, attach_weights, group_columns, prepare_data

# One-time footgun warnings (rule 18): fired at most once per process so they
# inform without nagging.
_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    _warnings.warn(message, ConventionWarning, stacklevel=2)


class IVResult(BaseModel):
    def __init__(
        self,
        *,
        formula: str,
        nobs: int,
        df_resid: int,
        df_model: int,
        cov_type: str,
        coefficients: pd.Series,
        std_errors: pd.Series,
        z_stats: pd.Series,
        p_values: pd.Series,
        conf_int: pd.DataFrame,
        rsd: float,
        first_stage_f: pd.Series,
        cragg_donald_f: float,
        hansen_j_stat: float,
        hansen_j_p: float,
        hansen_j_dof: int,
        fitted: pd.Series,
        residuals: pd.Series,
        call: dict[str, Any],
        _fit: Any = None,
        _exog_names: list[str] | None = None,
        _endog_names: list[str] | None = None,
    ) -> None:
        self.formula = formula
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
        self.rsd = rsd
        self.first_stage_f = first_stage_f
        self.cragg_donald_stat = cragg_donald_f
        self.hansen_j_stat = hansen_j_stat
        self.hansen_j_p_value = hansen_j_p
        self.hansen_j_dof = hansen_j_dof
        self.fitted_values = fitted if fitted is not None else pd.Series(dtype=float)
        self.residuals = residuals
        self._fit = _fit
        self._exog_var_names = _exog_names or []
        self._endog_var_names = _endog_names or []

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
        endog_name = self.formula.split("~")[0].strip()
        parts = self.formula.split("|", 1)
        instr_raw = parts[1].strip()
        fs_rows = []
        for var, fval in self.first_stage_f.items():
            fs_rows.append(f"  {var:<20s}  {fval:>8.4f}")

        fs_block = "\n".join(fs_rows)
        exog_str = ", ".join(self._exog_var_names) if self._exog_var_names else "none"
        endog_str = ", ".join(self._endog_var_names) if self._endog_var_names else "N/A"
        header = (
            f"                       IV-2SLS Regression Results                         \n"
            f"======================================================================\n"
            f"Dep. Variable:               {endog_name}\n"
            f"Exogenous:                   {exog_str}\n"
            f"Endogenous:                  {endog_str}\n"
            f"Instruments:                 {instr_raw}\n"
            f"No. Observations:            {self.nobs}\n"
            f"Df Residuals:                {self.df_resid}\n"
            f"Df Model:                    {self.df_model}\n"
            f"Covariance Type:             {self.vcov_label}\n"
            f"======================================================================\n"
            f"First-stage F (excluded instruments):\n{fs_block}\n"
            f"======================================================================\n"
            f"Cragg-Donald Wald F-stat:   {self.cragg_donald_stat:.4f}\n"
            f"Sargan (overid) chi2({self.hansen_j_dof}):".ljust(29) + f"{self.hansen_j_stat:.4f}\n"
            f"Sargan p-value:              {self.hansen_j_p_value:.6e}\n"
            f"======================================================================\n"
        )
        tbl = stata_table(self.tidy(), "z").to_string(index=False) + self._omitted_note()
        return (
            header + tbl +
            "\n======================================================================\n"
        )

    def vcov(self) -> pd.DataFrame:
        """Return the 2SLS/IV parameter variance-covariance matrix as a DataFrame."""
        cov_df = getattr(self, "_cov", None)
        if cov_df is not None:
            common = [c for c in self.coefficients.index if c in cov_df.index]
            return cov_df.loc[common, common]
        if self._fit is not None:
            cov = np.asarray(self._fit.cov, dtype=float)
            return pd.DataFrame(
                cov,
                index=self.coefficients.index,
                columns=self.coefficients.index,
            )
        raise RuntimeError(
            "vcov() requires a fitted model result."
        )

    def first_stage(self) -> pd.DataFrame:
        return pd.DataFrame({
            "Variable": self.first_stage_f.index,
            "F": self.first_stage_f.values,
        })


def iv(
    formula: str,
    data: pd.DataFrame,
    *,
    vcov: str | None = None,
    cluster: str | list[str] | None = None,
    weights: str | np.ndarray | pd.Series | None = None,
    lags: int | None = None,
    time: str | None = None,
    hac_adjust: bool = False,
    convention: str = "stata",
    entity: str | None = None,
    time_fe: str | None = None,
    fixed_effects: list[str] | None = None,
    fe_robust: str = "xtivreg",
    collinear: str = "drop",
) -> IVResult:
    """Estimate an IV-2SLS regression.

    Parameters
    ----------
    formula : str
        Three-part formula ``y ~ x1 + w1 + w2 | x1 ~ z1 + z2``
        where variables left of ``~`` inside the RHS block are endogenous,
        and variables left of ``|`` but outside the ``~`` block are exogenous.

        The old ``y ~ x1 + w1 | z1 + z2`` form, which treated every
        regressor as endogenous, was removed in 2.0 and raises ``ValueError``.

        Best practice: ``y ~ w1 + w2 | x1 ~ z1 + z2`` where ``w1, w2`` are
        exogenous controls, ``x1`` is the endogenous regressor, and
        ``z1, z2`` are instruments.
    data : pd.DataFrame
        Data containing all variables referenced in *formula*.
    vcov : str, optional
        Standard errors; the vocabulary is shared by every estimator
        and case-insensitive (see :mod:`verimetrics.core.vcov`).
        Default (``None``): ``"robust"``: Stata ``ivregress 2sls,
        vce(robust)`` (scaled per *convention*); with *entity*, cluster-robust
        on the entity as Stata ``xtivreg, fe vce(robust)`` (see *fe_robust*);
        cluster-robust when *cluster* is given.  Also ``"iid"``,
        ``"HC0"``–``"HC3"``, ``"robust"``, ``"cluster"``, ``"HAC"``.
    cluster : str or list of str, optional
        Column name(s) for cluster-robust standard errors.  Pass a single
        column name (e.g. ``cluster="firm"``).  Multi-way clustering is
        supported (pass a list of column names).
        Takes precedence over *vcov*.
    weights : str or array-like, optional
        Analytic weights for weighted 2SLS: a column name, or one value per row
        of *data*.  Same as Stata ``ivregress 2sls ... [aw=w]`` and R
        ``ivreg(weights = w)``.  Rows with a zero or missing weight are
        dropped.  With fixed effects, as R ``feols(weights = ~w)``.
    lags : int, optional
        Number of lags for Newey-West HAC (required when ``vcov="HAC"``).
    time : str, optional
        Column with the time index used to order observations for Newey-West
        HAC.  Observations are sorted by this column before fitting.
    hac_adjust : bool, default False
        Degrees-of-freedom correction for Newey-West HAC standard errors.
        When ``True``, the HAC variance is multiplied by ``N / (N - K)``,
        matching Stata's ``ivregress`` default behavior.
    convention : {"stata", "r"}, default "stata"
        IV standard-error convention (see :mod:`verimetrics.core.convention`).

        - ``"stata"`` (default): Stata ``ivregress 2sls``. The iid and
          robust variances use ``s2 = SSR / N`` and clustered SEs apply **no**
          small-sample correction (``ivregress.ado`` lines 637-714).
        - ``"r"``: R ``AER::ivreg`` + ``sandwich``. iid and HC variances use
          ``s2 = SSR / (N - K)`` and clustered SEs apply ``G / (G - 1)``.

        With absorbed fixed effects the clustered path always applies
        pyfixest's CRV1 correction (FUTURE_WORK open item).
    entity : str, optional
        Column name for entity (panel unit) fixed effects. If provided,
        entity FE are absorbed via pyfixest's ``| f1 + f2`` syntax.
    time_fe : str, optional
        Column name for time fixed effects. If *entity* is also provided,
        two-way fixed effects are used.
    fixed_effects : list of str, optional
        Column names for arbitrary N-way fixed effects. Takes precedence
        over *entity*/*time_fe* when provided -- pass **either**
        ``entity=``/``time_fe=`` **or** ``fixed_effects=``, not both
        (raises ``ValueError``).
    fe_robust : str, default "xtivreg"
        Controls how robust standard errors are computed for models with
        absorbed fixed effects (entity/time FE).  This is a
        convention toggle (rule 15): Stata and pyfixest disagree on what
        "robust" means once within-transformation is applied.

        ``"xtivreg"`` (default) -- matches Stata ``xtivreg, fe vce(robust)``
        exactly, which implements FE-robust SEs as **cluster-robust by the
        entity variable** (``_regress ..., cluster(id)`` on the demeaned
        data; see ``xtivreg.ado`` ``within`` program, the ``cluster==2``
        branch).  Implemented via pyfixest ``{"CRV1": fe_column}``.

        ``"hetero"`` -- matches the pre-fix pyfixest behavior: HC1/heteroskedasticity-robust SEs from pyfixest's wild-bootstrap-style
        meat (``vcov="HC1"``).  This does NOT match Stata's FE-robust and
        is exposed only for users who specifically want the HC1 convention
        on the demeaned data.

        This toggle is ignored when *cluster* is supplied (then *cluster*
        wins) or when ``vcov`` is ``nonrobust``/``HAC``.
    collinear : {"drop", "raise"}, default "drop"
        What to do with collinear regressors and redundant instruments.
        ``"drop"`` leaves them out with a warning, as Stata's ``ivregress``.

    Returns
    -------
    IVResult
        Immutable result object with coefficient arrays, weak-instrument
        diagnostics, and overidentification test (Hansen J statistic).
        ``first_stage_f`` tests the excluded instruments for each endogenous
        regressor, using the covariance chosen with *vcov*.
        ``cragg_donald_stat`` is the minimum-eigenvalue statistic and assumes
        iid errors whatever *vcov* is.

    Notes
    -----
    This function uses ``pyfixest.feols`` as the compute backend for
    non-HAC covariance types (HC1, iid, CRV1).  The Hansen J
    overidentification test is computed via
    a narrow ``linearmodels`` fallback call, since pyfixest does not
    expose it.  ``linearmodels`` is already a project
    dependency (used by ``gmm()``, ``abond()``, ``PanelContext``).

    **Breaking changes** (v1.1):
    - The default ``vcov`` changed from implicitly HC0 (via linearmodels
      ``"robust"`` + ``debiased=False``) to ``"HC1"`` (matching Stata
      ``ivregress 2sls, robust``).  This aligns with D1'.

    Examples
    --------
    >>> import verimetrics as vm
    >>> r = vm.iv("y ~ w1 + w2 | x1 ~ z1 + z2", data=df)
    >>> r.tidy()
    >>> r.first_stage()
    >>> r.cragg_donald_stat
    """
    if weights is not None:
        data = attach_weights(data, weights)
    data = prepare_data(data, group_columns(cluster, entity, time_fe, fixed_effects))
    _cluster_eff = cluster
    vcov_token = resolve_vcov(
        vcov, estimator="iv()", cluster=cluster, robust="robust",
        accepted={"iid", "HC0", "HC1", "HC2", "HC3", "robust", "cluster", "HAC"},
    )
    _internal_cov = {"iid": "nonrobust", "cluster": "robust"}.get(vcov_token, vcov_token)
    _conv = resolve_convention(convention, estimator="iv()")
    result = _iv_fit(
        formula=formula,
        data=data,
        cov_type=_internal_cov,
        cluster=_cluster_eff,
        weights=weights,
        lags=lags,
        time=time,
        hac_adjust=hac_adjust,
        debiased={"stata": False, "r": True}[_conv],
        entity=entity,
        time_fe=time_fe,
        fixed_effects=fixed_effects,
        fe_robust=fe_robust,
        collinear=collinear,
    )
    return stamp_sample(stamp_convention(stamp_vcov(result, vcov_token), _conv), data)


def _iv_fit(
    formula: str,
    data: pd.DataFrame,
    cov_type: str = "robust",
    cluster: str | list[str] | None = None,
    weights: str | np.ndarray | pd.Series | None = None,
    lags: int | None = None,
    time: str | None = None,
    hac_adjust: bool = False,
    debiased: bool = False,
    entity: str | None = None,
    time_fe: str | None = None,
    fixed_effects: list[str] | None = None,
    fe_robust: str = "xtivreg",
    collinear: str = "drop",
) -> IVResult:
    call = _capture_call(
        formula=formula, cov_type=cov_type, cluster=cluster,
        weights=weights if weights is None or isinstance(weights, str) else "<array>",
        lags=lags,
        time=time, hac_adjust=hac_adjust, debiased=debiased,
        entity=entity, time_fe=time_fe, fixed_effects=fixed_effects,
        fe_robust=fe_robust, collinear=collinear,
    )

    cov_type = validate_cov_type(
        cov_type,
        accepted={"nonrobust", "HC0", "HC1", "HC2", "HC3", "robust",
                  "heteroskedastic", "unadjusted", "homoskedastic", "HAC",
                  "kernel"},
        estimator="iv()",
    )

    # ---- validate FE specification (same pattern as fe()) ----
    if fixed_effects is not None and (entity is not None or time_fe is not None):
        raise SpecificationError(
            "Pass either fixed_effects= OR entity=/time_fe=, not both. "
            "fixed_effects= takes precedence and ignores entity=/time_fe=."
        )

    # D2: forbid HC2/HC3 on models with absorbed fixed effects
    has_fe = (entity is not None or time_fe is not None or fixed_effects is not None)
    if cov_type in ("HC2", "HC3") and has_fe:
        raise VcovTypeNotSupportedError(cov_type)

    # Validate fe_robust convention toggle
    if fe_robust not in ("xtivreg", "hetero"):
        raise SpecificationError(
            "iv(): fe_robust must be 'xtivreg' (Stata xtivreg,fe vce(robust) "
            "= CRV1 by entity) or 'hetero' (pyfixest HC1). "
            f"Got {fe_robust!r}."
        )

    # Footgun (rule 18): default debiased=False uses Stata's SE convention
    # (s2=SSR/N, no cluster SSC). R users comparing to AER::ivreg/sandwich
    # will see different SEs. Warn once so the divergence is discoverable.
    if not debiased:
        _warn_once(
            "iv_debiased_stata",
            "iv() uses the Stata SE convention by default (s2=SSR/N; no cluster "
            "SSC). R users comparing to AER::ivreg + sandwich should pass "
            "convention='r' to match R's s2=SSR/(N-K) and G/(G-1) cluster SSC.",
        )

    if cov_type == "clustered" and cluster is None:
        raise SpecificationError(
            "iv(): cov_type='clustered' requires a `cluster` column. "
            "Pass cluster='<column>' to request cluster-robust IV standard errors."
        )

    if cluster is not None:
        if isinstance(cluster, (list, tuple)):
            if len(cluster) > 1:
                raise NotImplementedError(
                    "iv(): multi-way clustering is not supported for IV-2SLS. "
                    "pyfixest CRV1 only supports one-way clustering for IV. "
                    "Pass a single cluster column (e.g. cluster='firm'). "
                    "For multi-way clustered IV, use linearmodels directly."
                )
            cluster = cluster[0]
        if cluster not in data.columns:
            raise errors.missing_column_error(cluster, data.columns.tolist())

    if cov_type == "HAC":
        if lags is None:
            raise SpecificationError(
                "Newey-West HAC requires `lags` (e.g. lags=1)."
            )
        if time is not None:
            data = data.sort_values(time)

    parsed = _parse_iv_formula(formula, data, collinear=collinear, estimator="iv()")
    root_w: np.ndarray | None = None
    if weights is not None and not has_fe:
        # Weighted 2SLS is 2SLS on data multiplied by sqrt(w), constant included.
        # Weights are scaled to mean 1, as Stata's aweights, so the root MSE is
        # on the scale of y.
        w = data.loc[parsed["index"], WEIGHTS].to_numpy(dtype=float)
        root_w = np.sqrt(w / w.mean())
        parsed["y"] = parsed["y"] * root_w
        parsed["X"] = parsed["X"] * root_w[:, None]
        parsed["instr_matrix"] = parsed["instr_matrix"] * root_w[:, None]
    endog_vars = parsed["endog_vars"]
    exog_idx = parsed["exog_idx"]
    exog_vars_in_formula = [parsed["coef_names"][i] for i in exog_idx
                            if parsed["coef_names"][i] != "Intercept"]

    # Determine FE columns
    fe_parts: list[str] = []
    if fixed_effects is not None:
        fe_parts = list(fixed_effects)
    else:
        if entity is not None:
            fe_parts.append(entity)
        if time_fe is not None:
            fe_parts.append(time_fe)

    # ---- determine routing: pyfixest vs linearmodels fallback ----
    # linearmodels is used for: nonrobust, robust/HC1, HC0, HC2, HC3,
    #   cluster (debiased=False to match Stata ivregress default), HAC, kernel.
    # pyfixest is used for: FE models (entity/time_fe/fixed_effects) with
    #   HC1/robust vcov.  FE absorption is the primary pyfixest capability
    #   for IV; linearmodels doesn't support FE in IV.
    # Source for cluster exception: ivregress.ado lines 637-714 — no SSC
    # applied without `small` option.
    use_lm = not has_fe  # linearmodels for all non-FE cases

    if use_lm:
        result = _iv_linearmodels_path(
            formula=formula,
            parsed=parsed,
            cov_type=cov_type,
            cluster=cluster,
            lags=lags,
            time=time,
            hac_adjust=hac_adjust,
            debiased=debiased,
            fe_parts=fe_parts,
            exog_vars=exog_vars_in_formula,
            endog_vars=endog_vars,
            root_w=root_w,
            call=call,
        )
        return cast(IVResult, stamp_omitted(result, parsed["omitted"]))

    # ---- pyfixest path ----
    result = _iv_pyfixest_path(
        formula=formula,
        parsed=parsed,
        cov_type=cov_type,
        cluster=cluster,
        lags=lags,
        time=time,
        hac_adjust=hac_adjust,
        debiased=debiased,
        fe_parts=fe_parts,
        fe_robust=fe_robust,
        exog_vars=exog_vars_in_formula,
        endog_vars=endog_vars,
        call=call,
    )
    return cast(IVResult, stamp_omitted(result, parsed["omitted"]))


def _iv_pyfixest_path(
    *,
    formula: str,
    parsed: dict,
    cov_type: str,
    cluster: str | list[str] | None,
    lags: int | None,
    time: str | None,
    hac_adjust: bool,
    debiased: bool,
    fe_parts: list[str],
    fe_robust: str = "xtivreg",
    exog_vars: list[str],
    endog_vars: list[str],
    call: dict[str, Any],
) -> IVResult:
    """Run IV estimation through pyfixest and translate to IVResult."""
    import pyfixest as pf

    data_index = parsed["index"]
    y_arr = parsed["y"]
    X_full = parsed["X"]
    all_cols = parsed["coef_names"]
    endog_idx = parsed["endog_idx"]
    instr_matrix = parsed["instr_matrix"]

    # The matrices are already evaluated, so pyfixest gets plain column names:
    # labels such as ``C(g)[T.b]``, ``w:v`` or ``np.log(y)`` would be parsed
    # again as formula terms.  ``labels`` maps the coefficients back.
    y_name = "_vm_y"
    x_names = [f"_vm_x{i}" for i in range(len(all_cols))]
    instr_col_names = [f"_vm_z{i}" for i in range(instr_matrix.shape[1])]
    labels = dict(zip(x_names, all_cols))

    exog_part = " + ".join(
        x_names[i] for i in parsed["exog_idx"] if all_cols[i] != "Intercept"
    )
    endog_part = " + ".join(x_names[i] for i in endog_idx)
    instr_part = " + ".join(instr_col_names)
    pf_y_rhs = f"{y_name} ~ {exog_part or '1'}"

    # Fixed effects, clusters and the time index get plain names too.
    group = {c: f"_vm_g{i}" for i, c in enumerate(group_columns(fe_parts, cluster, time))}
    fe_names = [group[c] for c in fe_parts]
    fe_block = " + ".join(fe_names) if fe_parts else None
    pf_fml = _pfc.iv_formula(pf_y_rhs, fe_block, endog_part, instr_part)

    # Determine vcov for pyfixest
    pf_vcov: Any
    cov_label: str
    if cluster is not None:
        # Footgun (rule 18): `debiased` does NOT reach this FE path.  pyfixest
        # applies its default CRV1 small-sample correction either way (0.60
        # silently ignored the old "debiased" dict key; 0.70 rejects it).
        # Open item in FUTURE_WORK ("iv(): `debiased` has no effect on FE-IV
        # cluster-robust SEs").
        pf_vcov = {"CRV1": group[group_columns(cluster)[0]]}
        cov_label = f"clustered({cluster})"
    elif cov_type == "HAC":
        # pyfixest NW requires post-hoc vcov() call; fit with HC1 first
        pf_vcov = "HC1"
        cov_label = f"HAC({lags})"
    elif cov_type in ("nonrobust", "unadjusted", "homoskedastic"):
        pf_vcov = "iid"
        cov_label = cov_type
    elif cov_type in ("HC1", "robust", "heteroskedastic"):
        # FE-robust convention divergence (rule 15 toggle `fe_robust`):
        #   * "xtivreg" (default) -> Stata xtivreg,fe vce(robust) computes
        #     robust SEs as CRV1 clustered by the entity FE column (see
        #     xtivreg.ado `within` program, cluster==2 branch:
        #     `_regress ..., cluster(id)` on demeaned data).  Matches
        #     Stata to <=1e-6 (verified vs archive/iv_fe_diag.do).
        #   * "hetero" -> pyfixest HC1 wild-bootstrap-style meat on the
        #     demeaned data (pre-fix behavior); does NOT match Stata FE
        #     robust and is exposed only as an intentional alternative.
        if fe_parts and fe_robust == "xtivreg":
            pf_vcov = {"CRV1": fe_names[0]}
            cov_label = f"robust (xtivreg: CRV1 by {fe_parts[0]})"
        else:
            # HC1 already includes the N/(N-K) factor; debiased only changes
            # the residual s2 scale for the iid/nonrobust case below.
            pf_vcov = "HC1"
            cov_label = "robust"
    else:
        pf_vcov = "HC1"
        cov_label = cov_type

    original_data = parsed["original_data"]
    w = np.ones(len(y_arr))
    weighted = original_data is not None and WEIGHTS in original_data.columns
    if weighted:
        w = original_data.loc[data_index, WEIGHTS].to_numpy(dtype=float)
        w = w / w.mean()  # as Stata's aweights
    pf_weights = {"weights": WEIGHTS} if weighted else {}
    work = pd.DataFrame(
        np.column_stack([y_arr, X_full, instr_matrix]),
        columns=[y_name, *x_names, *instr_col_names],
        index=data_index,
    )

    if weighted:
        work[WEIGHTS] = w

    # Add FE, cluster, and time columns from the original data
    if original_data is not None:
        extra_cols = list(fe_parts)
        if cluster is not None:
            if isinstance(cluster, list):
                extra_cols.extend(cluster)
            else:
                extra_cols.append(cluster)
        if cov_type == "HAC" and time is not None:
            extra_cols.append(time)
        for col in extra_cols:
            if col in original_data.columns:
                work[group[col]] = original_data.loc[data_index, col].to_numpy()

    # Validate that FE columns are present in the working data
    for col in fe_parts:
        if group[col] not in work.columns:
            raise SpecificationError(
                f"iv(): FE column '{col}' not found in working data. "
                "This indicates an internal error in formula parsing."
            )

    # Keep singleton groups, as Stata xtivreg and `fe` do (pyfixest drops them
    # by default).  They leave the coefficients unchanged but count in N, the
    # groups and the clusters, and every row keeps its own residual: residuals
    # are labelled by position below, so no row may be dropped here.
    fit = pf.feols(
        pf_fml, data=work, vcov=pf_vcov, fixef_rm="none", **pf_weights,
        # HC0 is HC1 without the N/(N-K) factor.
        ssc=pf.ssc(k_adj=cluster is not None or cov_type != "HC0"),
    )

    # Apply HAC post-hoc if needed
    # NOTE: pyfixest's NW already applies N/(N-K) internally (matching
    # Stata's `newey`).  The `hac_adjust` parameter is a no-op here;
    # it only affects the linearmodels fallback path.
    if cov_type == "HAC" and time is not None and cluster is None:
        fit.vcov("NW", vcov_kwargs={"time_id": group[time], "lag": lags})

    # Extract results from pyfixest
    kept_columns = list(fit.coef().index)
    coef_dict = fit.coef().to_dict()
    se_dict = fit.se().to_dict()
    tstat_dict = fit.tstat().to_dict()
    pvalue_dict = fit.pvalue().to_dict()
    ci_df = fit.confint()

    coef_arr = np.array([coef_dict.get(c, 0.0) for c in kept_columns])
    se_arr = np.array([se_dict.get(c, np.nan) for c in kept_columns])
    t_arr = np.array([tstat_dict.get(c, np.nan) for c in kept_columns])
    p_arr = np.array([pvalue_dict.get(c, np.nan) for c in kept_columns])

    conf_lower = np.array([ci_df.loc[c, ci_df.columns[0]] if c in ci_df.index else np.nan for c in kept_columns])
    conf_upper = np.array([ci_df.loc[c, ci_df.columns[1]] if c in ci_df.index else np.nan for c in kept_columns])
    conf_arr = np.column_stack([conf_lower, conf_upper])

    n = _pfc.n_obs(fit)
    k = len(kept_columns)

    # Back to the formula's labels
    kept_columns = [labels.get(c, c) for c in kept_columns]

    # Compute absorbed DOF
    n_absorbed = _count_absorbed_dof(work, fe_names) if fe_parts else 0
    df_resid_adj = max(n - n_absorbed - k, 1)

    # Residuals and fitted values
    residuals_arr = fit.resid()
    fitted_arr = y_arr - residuals_arr

    # First-stage F statistics
    fs_f_stats = {}
    first_stage_model = _pfc.first_stage_model(fit)
    if first_stage_model is not None:
        # Joint first-stage F for all instruments
        joint_f = _pfc.first_stage_f(fit)
        # For single endogenous variable, this IS the per-endog F
        for ev in endog_vars:
            fs_f_stats[ev] = joint_f

    fs_f_series = pd.Series(fs_f_stats, name="F") if fs_f_stats else pd.Series(dtype=float, name="F")

    # Cragg-Donald assumes iid errors whatever `vcov` is.  pyfixest allows one
    # endogenous regressor, for which it equals the iid first-stage F.
    cragg_donald = float("nan")
    if fs_f_stats:
        iid_fit = fit if pf_vcov == "iid" else pf.feols(
            pf_fml, data=work, vcov="iid", fixef_rm="none", **pf_weights,
        )
        cragg_donald = _pfc.first_stage_f(iid_fit)

    hansen_j, hansen_p, hansen_dof = _fe_overid_test(
        work=work,
        residuals=residuals_arr,
        regressors=[x_names[i] for i in parsed["exog_idx"] if all_cols[i] != "Intercept"],
        instruments=instr_col_names,
        fe_parts=fe_names,
        n_endog=len(endog_idx),
    )

    # Covariance matrix
    _cov = pd.DataFrame(
        _pfc.vcov(fit),
        index=kept_columns,
        columns=kept_columns,
    )

    # RSd
    ssr = float(np.sum(w * residuals_arr ** 2))
    rsd = float(np.sqrt(ssr / max(df_resid_adj, 1)))

    result = IVResult(
        formula=formula,
        nobs=n,
        df_resid=df_resid_adj,
        df_model=k,
        cov_type=cov_label,
        coefficients=pd.Series(coef_arr, index=kept_columns),
        std_errors=pd.Series(se_arr, index=kept_columns),
        z_stats=pd.Series(t_arr, index=kept_columns),
        p_values=pd.Series(p_arr, index=kept_columns),
        conf_int=pd.DataFrame({"lower": conf_arr[:, 0], "upper": conf_arr[:, 1]}, index=kept_columns),
        rsd=rsd,
        first_stage_f=fs_f_series,
        cragg_donald_f=cragg_donald,
        hansen_j_stat=hansen_j,
        hansen_j_p=hansen_p,
        hansen_j_dof=hansen_dof,
        fitted=pd.Series(fitted_arr, index=data_index, name="fitted"),
        residuals=pd.Series(residuals_arr, index=data_index, name="residuals"),
        call=call,
        _fit=None,
        _exog_names=exog_vars,
        _endog_names=endog_vars,
    )
    object.__setattr__(result, "_cov", _cov)
    return result


def _iv_linearmodels_path(
    *,
    formula: str,
    parsed: dict,
    cov_type: str,
    cluster: str | list[str] | None,
    lags: int | None,
    time: str | None,
    hac_adjust: bool,
    debiased: bool,
    fe_parts: list[str],
    endog_vars: list[str],
    exog_vars: list[str],
    root_w: np.ndarray | None = None,
    call: dict[str, Any],
) -> IVResult:
    """Fallback path using linearmodels for nonrobust/HC0/HC2/HC3 and cluster.

    For cluster-robust IV, ``debiased=False`` (default) applies **no SSC** to
    the cluster VCE, matching Stata's ``ivregress 2sls`` default (no ``small``
    option; ``ivregress.ado`` lines 637-714).  ``debiased=True`` applies the
    ``G/(G-1)`` small-sample correction, matching R's ``sandwich::vcovCL``
    default.  For the nonrobust/HC estimators, ``debiased=True`` uses
    ``s2 = SSR/(N-K)`` (R/AER convention) while ``debiased=False`` uses
    ``SSR/N`` (Stata ``ivregress`` convention).
    """
    y_arr = parsed["y"]
    X_full = parsed["X"]
    exog_idx = parsed["exog_idx"]
    endog_idx = parsed["endog_idx"]
    instr_matrix = parsed["instr_matrix"]

    # linearmodels collapses HC0/HC2/HC3 to HC1, so we cannot trust its SEs
    # for those variants.  We still fit via linearmodels (cov_type="robust")
    # to obtain first-stage F, Hansen J, residuals and coefficients, then
    # overwrite std_errors with the hand-rolled MacKinnon-White sandwich
    # (see _iv_hc_sandwich) that matches R's sandwich::vcovHC exactly.
    _HC_HANDROLLED = {"HC0", "HC2", "HC3"}
    _IV_COV_MAP = {
        "nonrobust": "unadjusted",
        "HC0": "robust",
        "HC1": "robust",
        "HC2": "robust",
        "HC3": "robust",
        "robust": "robust",
        "heteroskedastic": "robust",
        "unadjusted": "unadjusted",
        "homoskedastic": "unadjusted",
    }

    # Hand linearmodels named frames so its parameter index carries the
    # formula's variable names (``Intercept``, ``w``, ``x``).  Bare arrays are
    # labelled ``exog.0`` / ``exog.1`` / ``endog`` by linearmodels, which leaked
    # into ``coefficients``, ``tidy()`` and ``first_stage_f`` before 1.4.5.
    # Column order is unchanged ([X_exog, X_endog]), so the numbers and the
    # positional alignment with ``_iv_hc_sandwich`` below are identical.
    coef_names_in = parsed["coef_names"]
    X_exog = (
        pd.DataFrame(X_full[:, exog_idx], columns=[coef_names_in[i] for i in exog_idx])
        if exog_idx else None
    )
    X_endog = pd.DataFrame(
        X_full[:, endog_idx], columns=[coef_names_in[i] for i in endog_idx],
    )
    # The estimates use the instruments only through the first-stage fitted
    # values, so linearmodels is given those.  Given the instruments themselves
    # it takes several pseudo-inverses of an n-row matrix.
    first = _project_on_instruments(y_arr, X_full, instr_matrix, exog_idx, endog_idx)
    Z_arr = first["fitted"]

    # Get cluster array from original data if needed
    cluster_arr = None
    if cluster is not None:
        original_data = parsed.get("original_data")
        if original_data is not None and cluster in original_data.columns:
            cluster_arr = original_data.loc[parsed["index"], cluster].values
        else:
            raise DataError(
                f"iv(): cluster column '{cluster}' not found in data."
            )

    from linearmodels.iv import IV2SLS as LM_IV2SLS
    try:
        if cluster is not None:
            # debiased=False (default) applies NO SSC, matching Stata's
            # ivregress 2sls default (no small option; ivregress.ado 637-714).
            # debiased=True applies the G/(G-1) SSC, matching R sandwich::vcovCL.
            fitted = LM_IV2SLS(y_arr, X_exog, X_endog, Z_arr).fit(
                cov_type="clustered",
                clusters=cluster_arr,
                debiased=debiased,
            )
            cov_label = f"clustered({cluster})"
        elif cov_type == "HAC":
            fitted = LM_IV2SLS(y_arr, X_exog, X_endog, Z_arr).fit(
                cov_type="kernel",
                debiased=hac_adjust,
                bandwidth=lags,
            )
            cov_label = f"HAC({lags})"
        else:
            # `debiased` controls the variance scale s2 = SSR/dof and the
            # residual DOF used by linearmodels:
            #   * debiased=False (default) => s2 = SSR/N, matching Stata's
            #     ivregress (nonrobust AND robust).
            #   * debiased=True => s2 = SSR/(N-K), matching R's AER::ivreg /
            #     sandwich::vcovHC(vcovHC type="HC1") and sandwich::vcovCL.
            # This is the Stata-vs-R convention divergence for IV SEs; the
            # `debiased` toggle selects which reference to match (rule 15).
            # HAC uses `hac_adjust` instead (see branch above).
            fitted = LM_IV2SLS(y_arr, X_exog, X_endog, Z_arr).fit(
                cov_type=_IV_COV_MAP.get(cov_type, "robust"),
                debiased=debiased,
            )
            cov_label = cov_type
    except Exception as e:
        raise RuntimeError(f"IV2SLS estimation failed: {e}") from e

    coef_arr = fitted.params.values
    se_arr = fitted.std_errors.values
    z_arr = fitted.tstats.values
    p_arr = fitted.pvalues.values
    conf_arr = fitted.conf_int(level=0.95).values

    # Override SEs for HC0/HC2/HC3 with the hand-rolled MacKinnon-White
    # sandwich that matches R's sandwich::vcovHC (linearmodels collapses them
    # to HC1).  linearmodels' parameter order is [X_exog, X_endog], identical
    # to parsed["X"] column order, so positional alignment is exact.
    hand_cov: np.ndarray | None = None
    if cov_type in _HC_HANDROLLED and cluster is None and cov_type != "HAC":
        hand_cov = _iv_hc_sandwich(
            y_arr=y_arr,
            X_full=X_full,
            Xp=np.column_stack([X_full[:, exog_idx], Z_arr]),
            kind=cov_type,
        )
        se_arr = errors.se_from_vcov(hand_cov, "iv()")
        z_arr = coef_arr / se_arr
        # two-sided normal p-values
        p_arr = 2.0 * (1.0 - _norm_cdf(np.abs(z_arr)))
        conf_arr = np.column_stack([
            coef_arr - 1.959963984540054 * se_arr,
            coef_arr + 1.959963984540054 * se_arr,
        ])

    coef_names = fitted.params.index.tolist()
    conf_int = pd.DataFrame(
        {"lower": conf_arr[:, 0], "upper": conf_arr[:, 1]},
        index=coef_names,
    )

    residuals_arr = fitted.resids.values
    fitted_arr = y_arr - residuals_arr

    fs_f_series, cragg_donald = _first_stage_diagnostics(
        X_full=X_full,
        instr_matrix=instr_matrix,
        exog_idx=exog_idx,
        endog_idx=endog_idx,
        endog_names=[coef_names_in[i] for i in endog_idx],
        first=first,
        cov_type=cov_type,
        cluster_arr=cluster_arr,
        lags=lags,
        hac_adjust=hac_adjust,
    )

    # Sargan: N * R^2 of the 2SLS residuals on all instruments.
    n_over = instr_matrix.shape[1] - len(endog_idx)
    if n_over > 0:
        from scipy.stats import chi2
        in_span = first["R"] @ np.append(-coef_arr, 1.0)
        hansen_j = float(len(y_arr) * (in_span @ in_span) / np.sum(residuals_arr**2))
        hansen_p = float(chi2.sf(hansen_j, n_over))
    else:
        hansen_j, hansen_p = 0.0, 1.0

    df_resid_adj = max(int(fitted.df_resid), 1)
    if root_w is not None:  # back to the scale of y
        fitted_arr = np.asarray(fitted_arr).ravel() / root_w
        residuals_arr = np.asarray(residuals_arr).ravel() / root_w

    result = IVResult(
        formula=formula,
        nobs=int(fitted.nobs),
        df_resid=df_resid_adj,
        df_model=int(fitted.df_model),
        cov_type=cov_label,
        coefficients=pd.Series(coef_arr, index=coef_names),
        std_errors=pd.Series(se_arr, index=coef_names),
        z_stats=pd.Series(z_arr, index=coef_names),
        p_values=pd.Series(p_arr, index=coef_names),
        conf_int=conf_int,
        rsd=float(np.sqrt(fitted.s2)) if hasattr(fitted, "s2") else float("nan"),
        first_stage_f=fs_f_series,
        cragg_donald_f=cragg_donald,
        hansen_j_stat=hansen_j,
        hansen_j_p=hansen_p,
        hansen_j_dof=max(n_over, 0),
        fitted=pd.Series(fitted_arr, index=parsed["index"], name="fitted"),
        residuals=pd.Series(residuals_arr, index=parsed["index"], name="residuals"),
        call=call,
        _fit=fitted,
        _exog_names=exog_vars,
        _endog_names=endog_vars,
    )
    if hand_cov is not None:
        object.__setattr__(
            result, "_cov", pd.DataFrame(hand_cov, index=coef_names, columns=coef_names),
        )
    return result


def _project_on_instruments(
    y: np.ndarray, X: np.ndarray, instruments: np.ndarray,
    exog_idx: list[int], endog_idx: list[int],
) -> dict[str, np.ndarray]:
    """First stage of 2SLS from one QR of ``[Z, X_endog, y]``, ``Z = [W, instruments]``.

    Returns ``Pi`` (first-stage coefficients), ``fitted`` (``Z @ Pi``) and ``R``,
    ``Z_inv`` (inverse of the triangular factor of ``Z``) and the
    coordinates of ``[W, X_endog, y]`` in an orthonormal basis of ``Z``.  The
    squared length of a combination of the columns of ``R`` is that of the
    projection on ``Z`` of the same combination of ``[W, X_endog, y]``.
    """
    from scipy.linalg import solve_triangular

    W, k_w = X[:, exog_idx], len(exog_idx)
    k = k_w + instruments.shape[1]
    upper = triangular_factor([W, instruments, X[:, endog_idx], y[:, None]])[:k]
    Pi = solve_triangular(upper[:, :k], upper[:, k:-1])
    return {
        "Pi": Pi, "fitted": W @ Pi[:k_w] + instruments @ Pi[k_w:],
        "Z_inv": solve_triangular(upper[:, :k], np.eye(k)),
        "R": np.column_stack([upper[:, :len(exog_idx)], upper[:, k:]]),
    }


def _first_stage_diagnostics(
    *,
    X_full: np.ndarray,
    instr_matrix: np.ndarray,
    exog_idx: list[int],
    endog_idx: list[int],
    endog_names: list[str],
    first: dict[str, np.ndarray],
    cov_type: str,
    cluster_arr: np.ndarray | None,
    lags: int | None,
    hac_adjust: bool,
) -> tuple[pd.Series, float]:
    """First-stage F of the excluded instruments, and the Cragg-Donald statistic.

    Each endogenous regressor is regressed on the exogenous regressors and the
    instruments.  Its F tests the **instruments only**, ``b' V^-1 b / L`` with
    ``V`` the OLS covariance of the requested type.  The linearmodels
    ``first_stage.individual[...].f_statistic`` used up to 2.0.1 is the wrong
    quantity: it tests every slope, controls included, and is an undivided
    chi2 when ``debiased=False``.

    The Cragg-Donald statistic is the minimum eigenvalue of the matrix
    first-stage F (Stock & Yogo 2005).  It assumes iid errors whatever
    ``cov_type`` is, and equals the iid F with one endogenous regressor.

    Neither depends on ``convention``: the first stage is OLS, where Stata
    ``regress`` and R ``lm`` + ``sandwich`` use the same corrections.
    """
    W = X_full[:, exog_idx]
    X = X_full[:, endog_idx]
    n, k_w, n_instr = W.shape[0], W.shape[1], instr_matrix.shape[1]
    k = k_w + n_instr
    if n <= k or n_instr == 0:
        return pd.Series(float("nan"), index=endog_names, name="F"), float("nan")

    Pi = first["Pi"]
    V_hat = X - first["fitted"]
    sigma = V_hat.T @ V_hat / (n - k)

    # Explained by the instruments after partialling out W, per instrument.
    X_w = X - W @ np.linalg.lstsq(W, X, rcond=None)[0]
    explained = (X_w.T @ X_w - V_hat.T @ V_hat) / n_instr
    # Smallest eigenvalue of sigma^-1 explained, as the inverse of the largest one of
    # explained^-1 sigma: a regressor that is its own instrument has sigma = 0.
    perfect = np.sum(V_hat**2, axis=0) <= 1e-24 * np.sum(X**2, axis=0)
    sigma[perfect, :] = sigma[:, perfect] = 0.0
    try:
        largest = float(np.linalg.eigvals(np.linalg.solve(explained, sigma)).real.max())
        cragg_donald = 1.0 / largest if largest > 0 else float("inf")
    except np.linalg.LinAlgError:
        cragg_donald = 0.0

    iid = cov_type in ("nonrobust", "unadjusted", "homoskedastic") and cluster_arr is None
    Z = None if iid else np.column_stack([W, instr_matrix])
    fs = {}
    for j, name in enumerate(endog_names):
        if perfect[j]:
            fs[name] = float("inf")
            continue
        resid = V_hat[:, j]
        if Z is None:
            cov = sigma[j, j] * first["Z_inv"] @ first["Z_inv"].T
        elif cluster_arr is not None:
            codes = pd.factorize(cluster_arr)[0]
            g = codes.max() + 1
            cov = multiway_cluster_cov(Z, resid, [codes])
            cov *= g / (g - 1) * (n - 1) / (n - k) if g > 1 else float("nan")
        elif cov_type == "HAC":
            assert lags is not None
            cov = newey_west_cov(Z, resid, max_lags=lags, adjust=hac_adjust)
        else:
            kind = cov_type if cov_type in ("HC0", "HC2", "HC3") else "HC1"
            cov = white_cov(Z, resid, kind)
        b = Pi[k_w:, j]
        fs[name] = float(b @ np.linalg.solve(cov[k_w:, k_w:], b) / n_instr)
    return pd.Series(fs, name="F"), cragg_donald


def _fe_overid_test(
    *,
    work: pd.DataFrame,
    residuals: np.ndarray,
    regressors: list[str],
    instruments: list[str],
    fe_parts: list[str],
    n_endog: int,
) -> tuple[float, float, int]:
    """Overidentification statistic, p-value and degrees of freedom for the fixed-effects path.

    Sargan's ``N * R^2`` from regressing the 2SLS residuals on the exogenous
    regressors and the instruments, **with the same fixed effects absorbed**.
    The residuals already sum to zero within each fixed effect, so the total
    sum of squares needs no demeaning.  Instruments that the fixed effects
    absorb are dropped and do not count as overidentifying restrictions.

    Returns ``(0.0, 1.0, 0)`` when the model is exactly identified.
    """
    import pyfixest as pf
    from scipy.stats import chi2

    fml = f"_vm_e ~ {' + '.join([*regressors, *instruments])} | {' + '.join(fe_parts)}"
    with _warnings.catch_warnings():
        _warnings.filterwarnings("ignore", message=r".*collinear.*")
        aux = pf.feols(
            fml, data=work.assign(_vm_e=residuals), vcov="iid", fixef_rm="none",
            weights=WEIGHTS if WEIGHTS in work.columns else None,
        )
    w = work[WEIGHTS].to_numpy() if WEIGHTS in work.columns else np.ones(len(residuals))
    df = len(set(aux.coef().index) & set(instruments)) - n_endog
    if df <= 0:
        return 0.0, 1.0, 0
    r2 = 1.0 - float(np.sum(w * aux.resid() ** 2)) / float(np.sum(w * residuals**2))
    stat = len(residuals) * r2
    return stat, float(chi2.sf(stat, df)), df


def _iv_hc_sandwich(
    *,
    y_arr: np.ndarray,
    X_full: np.ndarray,
    Xp: np.ndarray,
    kind: str,
) -> np.ndarray:
    """Heteroskedasticity-consistent IV-2SLS SEs (HC0/HC1/HC2/HC3).

    Reproduces R ``sandwich::vcovHC`` on an ``AER::ivreg`` object to machine
    precision (verified against ``sandwich``/``AER`` source, rule 1).  The two
    details that ``linearmodels`` misses (it collapses all of HC0/HC2/HC3 to
    HC1) are:

    1. The estimating-function score uses the **instrument-projected
       regressors** ``Xp = P_Z X`` (``AER``'s ``estfun.ivreg`` returns
       ``residuals * model.matrix(component = "projected")``), not the raw
       regressors.  The bread is ``cov.unscaled = (Xp' Xp)^{-1}`` (R
       ``ivreg$cov.unscaled``) and the meat is
       ``Meat = (Xp * sqrt(scale))' (Xp * sqrt(scale))``.
    2. The MacKinnon-White leverage comes from ``AER::hatvalues.ivreg``,
       ``h_ii = diag( X (Xp'Xp)^{-1} X' Z (Z'Z)^{-1} Z' )`` -- NOT
       ``diag(X (Xp'Xp)^{-1} X' P_Z)`` (those differ by up to ~1e-2), and NOT
       ``diag(P_Z X (Xp'Xp)^{-1} X' P_Z)``.  Crucially R's leverage can be
       slightly *negative* (min observed ~ -1.2e-3); **do not clip the lower
       bound to 0** -- doing so distorts the ``1/(1-h)^k`` HC2/HC3 hardening
       and pushes HC3 past the 1e-6 tolerance.  Only an upper clip guards the
       ``1/(1-h)`` denominator (rule 16: see methodology/linear/iv_2sls.md).

    ``sandwich``'s built-in ``(1/n)`` factor and the ``bread = n * cov.unscaled``
    scaling cancel exactly, leaving ``V = (Xp' Xp)^{-1} Meat (Xp' Xp)^{-1}``.

    Parameters
    ----------
    Xp : np.ndarray
        ``P_Z X``, in the column order of ``X_full``.
    kind : {"HC0", "HC1", "HC2", "HC3"}
        HC variant.  ``debiased`` (SSR df scaling) is intentionally NOT applied
        here: R's ``sandwich::vcovHC`` bakes the ``n/(n-k)`` factor into HC1 only
        and uses raw residuals for HC0/HC2/HC3, which is what this reproduces.

    Returns
    -------
    np.ndarray
        Covariance matrix, aligned to ``X_full`` columns (incl. intercept).
    """
    if kind not in ("HC0", "HC1", "HC2", "HC3"):
        raise SpecificationError(f"_iv_hc_sandwich expects HC0/HC1/HC2/HC3, got {kind!r}.")
    n, k = X_full.shape
    if n <= k:
        raise SpecificationError("_iv_hc_sandwich requires n > k.")

    Bp = Xp.T @ Xp
    Bp_inv = np.linalg.inv(Bp)

    beta = Bp_inv @ Xp.T @ y_arr
    e = y_arr - X_full @ beta

    # MacKinnon-White leverage = AER::hatvalues.ivreg (source-confirmed):
    #   h_ii = diag( X (Xp'Xp)^{-1} X' Z (Z'Z)^{-1} Z' )
    # Only the upper bound is clipped to protect 1/(1-h); R allows small
    # negative leverage, and clipping the lower bound breaks HC3 parity.
    h = np.clip(np.einsum("ij,ij->i", X_full @ Bp_inv, Xp), -np.inf, 1.0 - 1e-12)

    if kind == "HC0":
        scale = e ** 2
    elif kind == "HC1":
        scale = e ** 2 * (n / (n - k))
    elif kind == "HC2":
        scale = e ** 2 / (1.0 - h)
    else:  # HC3
        scale = e ** 2 / (1.0 - h) ** 2

    # Meat uses the projected regressors Xp (R's estfun.ivreg), not raw X.
    Meat = (Xp * np.sqrt(scale)[:, None]).T @ (Xp * np.sqrt(scale)[:, None])
    V = Bp_inv @ Meat @ Bp_inv
    return V


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF via ``scipy.stats`` (used for hand-rolled p-values)."""
    from scipy.stats import norm as _norm

    return _norm.cdf(x)


def _parse_iv_formula(
    formula: str, data: pd.DataFrame, *, collinear: str = "drop", estimator: str = "iv()",
) -> dict:
    """Parse an IV/2SLS/GMM formula into aligned model matrices.

    Shared by :func:`iv` and :func:`verimetrics.models.linear.gmm.gmm` so the
    ``y ~ exog | endog ~ instruments`` grammar is implemented exactly once.

    Returns a dict with:

    * ``y`` : ndarray (n,) dependent vector.
    * ``X`` : ndarray (n, p) full regressor matrix (incl. intercept).
    * ``coef_names`` : list[str] of length ``p`` (X column labels).
    * ``exog_idx`` : positions of exogenous regressors (incl. intercept) in ``X``.
    * ``endog_idx`` : positions of endogenous regressors in ``X``.
    * ``instr_matrix`` : ndarray (n, L_instr) instrument variables only (intercept
      dropped) -- the explicit instruments named after ``~`` in the inner block.
    * ``has_inner_endog`` : whether the ``| endog ~ instruments`` syntax was used.
    * ``endog_vars`` : column labels of the endogenous regressors.
    * ``instr_names`` : column labels of ``instr_matrix``.
    * ``dep_var`` : the left-hand side as written.
    * ``index`` : pandas.Index of the kept (aligned, non-missing) rows.
    * ``dropped`` / ``original_n`` : row accounting.

    The instrument matrix ``Z`` handed to a GMM solver must be the exogenous
    regressors (their own instruments) concatenated with ``instr_matrix``;
    the caller assembles that.

    Each block is handed to formulaic as written and all blocks are evaluated in
    one pass, so operators (``*``, ``:``, ``-``, ``0``), ``I()`` and ``C()``
    mean the same as in :func:`ols`, and missing values drop the same rows
    everywhere.  Do not split the strings on operators here: doing so turned
    ``I(w**2)`` into ``I(w + 2)`` up to 2.0.1.  Columns are classified by the
    block they come from, never by matching names.

    ``0`` or ``- 1`` in the exogenous block removes the constant from the
    regressors and the instruments, as Stata's ``noconstant`` does.
    """
    if "|" not in formula:
        raise SpecificationError(
            "This estimator requires a three-part formula: 'y ~ exog | endog ~ instruments'"
        )

    y_part, instr_part = formula.split("|", 1)
    y_part = y_part.strip()
    instr_part = instr_part.strip()

    rhs_split = y_part.split("~", 1)
    dep_var = rhs_split[0].strip()
    rhs_expr = rhs_split[1].strip() if len(rhs_split) > 1 else ""

    has_inner_endog = "~" in instr_part
    if has_inner_endog:
        endog_expr, instr_expr = (p.strip() for p in instr_part.split("~", 1))
    else:
        # 'y ~ rhs | instruments' treated every regressor as endogenous,
        # which is wrong whenever there are exogenous controls.  It warned
        # from 1.x and was removed in 2.0.
        raise SpecificationError(
            f"The formula {formula!r} uses the 'y ~ rhs | instruments' form, "
            "which was removed in verimetrics 2.0 because it treated every "
            "regressor as endogenous. Name the endogenous regressors inside "
            "the instrument block: 'y ~ exog | endog ~ instruments', for "
            "example 'y ~ w | x ~ z1 + z2', or 'y ~ 1 | x ~ z' with no "
            "exogenous controls."
        )

    from formulaic import Formula

    if not endog_expr or not instr_expr:
        raise SpecificationError(
            f"The formula {formula!r} needs endogenous regressors and instruments: "
            "'y ~ exog | endog ~ instruments'."
        )
    main = Formula(f"{dep_var} ~ {rhs_expr or '1'}")
    spec = Formula(
        y=main.lhs, exog=main.rhs, endog=Formula(endog_expr), instr=Formula(instr_expr),
    )
    try:
        matrices = spec.get_model_matrix(data, na_action="drop")
    except Exception as e:
        msg = str(e)
        if "not present in the dataset" in msg or "is not present" in msg:
            import re as _re
            m = _re.search(r"`(\w+)`", msg)
            bad_col = m.group(1) if m else y_part
            raise errors.missing_column_error(bad_col, data.columns.tolist()) from e
        raise

    original_n = len(data)
    used_vars = list(spec.required_variables)
    yy = matrices.y
    keep = yy.index
    # Only the exogenous block decides whether there is a constant.
    X_endog = matrices.endog.drop(columns="Intercept", errors="ignore")
    Z_instr = matrices.instr.drop(columns="Intercept", errors="ignore")
    endog_vars = X_endog.columns.tolist()
    if not endog_vars:
        raise SpecificationError(
            f"The formula {formula!r} has no endogenous regressor before the inner '~'."
        )
    # A regressor listed in both blocks is endogenous.
    X_exog = matrices.exog.drop(columns=endog_vars, errors="ignore")
    XX = pd.concat([X_exog, X_endog], axis=1)

    # Warn once, after the instrument alignment, so the count and the column
    # list also cover rows dropped for missing instruments.
    dropped = original_n - len(keep)
    if dropped > 0:
        import warnings as _w
        _w.warn(
            errors.rows_dropped_warning(
                dropped, original_n, errors.columns_with_missing(data, used_vars),
            ),
            RowsDroppedWarning,
            stacklevel=3,
        )
    if len(keep) == 0:
        raise errors.empty_data_error(
            original_n, dropped, errors.columns_with_missing(data, used_vars),
        )

    # Collinear columns are left out in the order of the formula, exogenous
    # regressors first, as Stata's ivregress and the other estimators here do.
    check_collinear_arg(collinear, estimator)
    omitted = find_collinear(XX)
    report_omitted(omitted, collinear=collinear, estimator=estimator)
    X_exog = X_exog.drop(columns=omitted, errors="ignore")
    X_endog = X_endog.drop(columns=omitted, errors="ignore")
    endog_vars = X_endog.columns.tolist()
    if not endog_vars:
        raise CollinearityError(
            f"The endogenous regressors [{', '.join(omitted)}] are perfectly collinear with "
            "the exogenous ones, so nothing is left to instrument."
        )
    XX = pd.concat([X_exog, X_endog], axis=1)
    # An exogenous regressor listed again as an instrument is already one.
    Z_instr = Z_instr.drop(columns=XX.columns, errors="ignore")
    redundant = find_collinear(pd.concat([X_exog, Z_instr], axis=1))
    report_omitted_instruments(redundant, collinear=collinear, estimator=estimator)
    Z_instr = Z_instr.drop(columns=redundant)
    if Z_instr.shape[1] < len(endog_vars):
        raise SpecificationError(
            f"{estimator}: not identified. {len(endog_vars)} endogenous regressor(s) "
            f"[{', '.join(endog_vars)}] but {Z_instr.shape[1]} usable instrument(s) "
            f"[{', '.join(Z_instr.columns)}]."
        )

    y_arr = yy.values.ravel().astype(float)
    X_full = XX.values.astype(float)
    all_cols = XX.columns.tolist()
    instr_cols = Z_instr.columns.tolist()
    instr_matrix = Z_instr.values.astype(float)

    k_exog = X_exog.shape[1]
    exog_idx = list(range(k_exog))
    endog_idx = list(range(k_exog, len(all_cols)))

    return {
        "y": y_arr,
        "X": X_full,
        "coef_names": all_cols,
        "exog_idx": exog_idx,
        "endog_idx": endog_idx,
        "instr_matrix": instr_matrix,
        "has_inner_endog": has_inner_endog,
        "endog_vars": endog_vars,
        "instr_names": instr_cols,
        "dep_var": dep_var,
        "index": keep,
        "omitted": omitted,
        "dropped": original_n - len(keep),
        "original_n": original_n,
        "original_data": data,
    }


def _count_absorbed_dof(df: pd.DataFrame, fe_cols: list[str]) -> int:
    """Count absorbed degrees of freedom for N-way FE.

    Same formula as fe.py: ``sum(n_groups_i) - (k - 1)`` where ``k = len(fe_cols)``.
    """
    if not fe_cols:
        return 0
    n_groups = sum(df[c].nunique() for c in fe_cols if c in df.columns)
    return n_groups - (len(fe_cols) - 1)
