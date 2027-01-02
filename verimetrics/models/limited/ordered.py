"""Ordered logit / ordered probit estimators (``ologit`` / ``oprobit``).

Backend: ``statsmodels.miscmodels.ordinal_model.OrderedModel`` (same
statsmodels pattern as ``verimetrics/models/discrete/logit.py``). The MLE is
polished with a high-precision L-BFGS-B pass so the point estimates, cutpoints,
and OIM standard errors match Stata ``ologit`` / ``oprobit`` and R
``MASS::polr`` to ``1e-6`` (the raw statsmodels optimizer stops ~3e-5 short of
Stata; see ``methodology/limited/ordered.md`` root cause).

Supports ``formula`` + ``data``, ``vcov`` in
``{iid, HC0, HC1, HC2, HC3}``, and ``distr`` (``"logit"`` / ``"probit"``).
No fixed-effects arguments: Stata/R base ``ologit`` / ``oprobit`` have none.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from verimetrics.core.call_capture import capture_call as _capture_call
from verimetrics.core.vcov import resolve_vcov, stamp_vcov
from verimetrics._internal.collinear import check_collinear_arg, drop_collinear
from verimetrics.core.meta import stamp_sample, stamp_omitted
from verimetrics._internal import errors
from verimetrics.core.results import OrderedResult
from verimetrics.core.cov_type import validate_cov_type
from verimetrics.errors import DataError, RowsDroppedWarning, SpecificationError
from verimetrics._internal.formula import prepare_data


def _fit_ordered(
    formula: str,
    data: pd.DataFrame,
    distr: str,
    cov_type: str,
    collinear: str = "drop",
) -> OrderedResult:
    """Shared fitting routine for ``ologit`` / ``oprobit``."""
    check_collinear_arg(collinear, f"{distr}()")
    call = _capture_call(formula=formula, cov_type=cov_type, model_type=distr)

    cov_type = validate_cov_type(
        cov_type,
        accepted={"nonrobust", "HC0", "HC1", "HC2", "HC3"},
        estimator=f"{distr}()",
    )

    rhs_formula = formula.split("~", 1)[1].strip()

    from formulaic import Formula
    try:
        formula_obj = Formula(formula)
        model_spec = formula_obj.get_model_matrix(data, na_action="drop")
    except Exception as e:
        msg = str(e)
        if "not present in the dataset" in msg or "is not present" in msg:
            import re as _re
            m = _re.search(r"`(\w+)`", msg)
            bad_col = m.group(1) if m else formula.split("~", 1)[1].strip()
            raise errors.missing_column_error(bad_col, data.columns.tolist()) from e
        raise

    if hasattr(model_spec, "rhs"):
        XX = model_spec.rhs
        yy = model_spec.lhs
    else:
        from verimetrics._internal.formula import parse_formula as _parse
        yy, XX = _parse(formula, data)

    # The cutpoints play the constant's role, so a regressor collinear with a
    # constant (or with earlier regressors) is omitted, as Stata does.
    with_const = XX if "Intercept" in XX.columns else XX.assign(Intercept=1.0)[["Intercept", *XX.columns]]
    _, omitted = drop_collinear(with_const, collinear=collinear, estimator=f"o{distr}()")
    omitted = tuple(o for o in omitted if o != "Intercept")
    XX = XX.drop(columns=list(omitted))

    # OrderedModel supplies its own thresholds; drop any intercept column so
    # statsmodels does not raise "There should not be a constant in the model".
    intercept_cols = [c for c in XX.columns if str(c).strip() in ("Intercept", "const", "1")]
    if intercept_cols:
        XX = XX.drop(columns=intercept_cols)

    original_n = len(data)
    dropped = original_n - len(yy)
    if dropped > 0:
        warnings.warn(
            errors.rows_dropped_warning(
                dropped, original_n,
                errors.columns_with_missing(data, formula_obj.required_variables),
            ),
            RowsDroppedWarning,
            stacklevel=3,
        )
    if len(yy) == 0:
        raise errors.empty_data_error(
            original_n, dropped,
            errors.columns_with_missing(data, formula_obj.required_variables),
        )

    y_series = yy.iloc[:, 0] if hasattr(yy, "iloc") else pd.Series(yy)
    y_clean = pd.Series(y_series).reset_index(drop=True)
    X_clean = XX.reset_index(drop=True)

    cats = sorted(y_clean.dropna().astype(int).unique().tolist())
    if len(cats) < 3:
        raise DataError(
            f"{distr}() requires an ordered dependent variable with at least 3 "
            f"distinct integer levels; found {len(cats)}: {cats}."
        )
    y_cat = pd.Series(
        pd.Categorical(y_clean.astype(int).astype(str), categories=[str(c) for c in cats], ordered=True)
    )

    endog_name = y_clean.name if y_clean.name is not None else "y"

    from statsmodels.miscmodels.ordinal_model import OrderedModel
    model = OrderedModel(y_cat, X_clean, distr=distr)

    # 1) statsmodels default start (Nelder-Mead) for a stable starting point.
    start_fit = model.fit(disp=False, method="nm", maxiter=1000)
    start_params = np.asarray(start_fit.params, dtype=float)

    # 2) High-precision polish so point estimates / cutpoints / OIM SEs match
    #    Stata & R to 1e-6. The raw statsmodels optimizer converges ~3e-5 short.
    def _nll(p: np.ndarray) -> float:
        return float(-model.loglike(p))

    polished = minimize(
        _nll, start_params, method="L-BFGS-B",
        options={"gtol": 1e-12, "ftol": 1e-14, "maxiter": 10000},
    )
    params = polished.x

    # Cutpoints in Stata convention (cumulative thresholds, increasing).
    thr = model.transform_threshold_params(params)[1:-1]
    coef_names = list(X_clean.columns)
    cut_names = [f"cut{j + 1}" for j in range(len(thr))]
    all_names = coef_names + cut_names

    # Covariance: OIM from -hessian, or HC sandwich from EXACT analytical
    # observation scores (Stata's exact OIM-robust bread, see methodology).
    bread = np.linalg.inv(-model.hessian(params))
    if cov_type == "nonrobust":
        # statsmodels' Hessian is in its own threshold parameters (first
        # cutpoint, then log increments); map it to the cumulative cutpoints
        # the result reports, as the sandwich branch does.
        jac = _threshold_jacobian(params, X_clean.shape[1], len(cats))
        cov = jac @ bread @ jac.T
    else:
        cov = _sandwich_cov(model, params, bread, cov_type, cats)

    coef_arr = params[: len(coef_names)]
    se_arr = np.sqrt(np.diag(cov))
    n = int(model.nobs)
    k_total = len(params)

    z_arr = coef_arr / se_arr[: len(coef_names)]
    p_arr = 2.0 * _stats_norm_sf(np.abs(z_arr))
    crit = _stats_norm_ppf(0.975)
    conf_arr = np.column_stack([
        coef_arr - crit * se_arr[: len(coef_names)],
        coef_arr + crit * se_arr[: len(coef_names)],
    ])

    coefficients = pd.Series(coef_arr, index=coef_names)
    cutpoints = pd.Series(thr, index=cut_names)

    conf_int = pd.DataFrame(
        {"lower": conf_arr[:, 0], "upper": conf_arr[:, 1]},
        index=coef_names,
    )
    std_errors = pd.Series(se_arr[: len(coef_names)], index=coef_names)

    llf = float(-_nll(params))
    df_model = len(coef_names)
    df_resid = n - k_total

    # Fitted class probabilities (in-sample).
    proba = model.predict(params, which="prob")
    fitted_probs = pd.DataFrame(
        proba, index=XX.index,
        columns=[str(c) for c in cats],
    )
    fitted_class = pd.Series(
        np.array(cats)[np.argmax(proba, axis=1)],
        index=XX.index, name="predicted_class",
    )

    return stamp_omitted(OrderedResult(
        formula=formula,
        rhs_formula=rhs_formula,
        nobs=n,
        df_resid=df_resid,
        df_model=df_model,
        cov_type=cov_type,
        distr=distr,
        endog_name=endog_name,
        categories=cats,
        coefficients=coefficients,
        cutpoints=cutpoints,
        std_errors=std_errors,
        z_stats=pd.Series(z_arr, index=coef_names),
        p_values=pd.Series(p_arr, index=coef_names),
        conf_int=conf_int,
        llf=llf,
        fitted_probs=fitted_probs,
        fitted_class=fitted_class,
        call=call,
        model_type=distr,
        _cov=pd.DataFrame(cov, index=all_names, columns=all_names),
        _fit=model,
        _params=params,
    ), omitted)


def _threshold_jacobian(params: np.ndarray, p_exog: int, J: int) -> np.ndarray:
    """Jacobian of (β, cumulative cutpoints) with respect to statsmodels' parameters.

    statsmodels ``OrderedModel`` estimates ``(β, tau_1, delta_2..delta_{J-1})``
    with ``cut_m = tau_1 + Σ_{r=2..m} exp(delta_r)``.
    """
    k_nat = p_exog + J - 1
    Jmat = np.zeros((k_nat, k_nat))
    Jmat[:p_exog, :p_exog] = np.eye(p_exog)
    deltas = params[p_exog + 1:]        # delta_2..delta_{J-1}
    for mm in range(1, J):              # nat cutpoint index m (1..J-1)
        Jmat[p_exog + (mm - 1), p_exog] = 1.0
        for r in range(2, J):
            if mm >= r:
                Jmat[p_exog + (mm - 1), p_exog + (r - 1)] = np.exp(deltas[r - 2])
    return Jmat


def _sandwich_cov(
    model: Any, params: np.ndarray, bread: np.ndarray, cov_type: str, cats: list
) -> np.ndarray:
    """HC0/HC1/HC2/HC3 robust covariance from EXACT analytical observation scores.

    Stata ``ologit/oProbit, vce(robust)`` uses the OIM bread ``inv(-H)`` together
    with the outer-product-of-gradients meat ``Σ g_i g_i'`` evaluated at the exact
    (analytical) score vector over the full parameter vector ``(β, cut1..)`` in
    Stata's cumulative-cutpoint parameterization, with the small-sample factor
    ``n/(n-1)``. The numerical-score bread previously used here diverged from
    Stata by ~4e-4 (FUTURE_WORK.md / methodology/limited/ordered.md, open gap 4).
    """
    n = int(model.nobs)
    k_exog = model.exog.shape[1]
    p_exog = k_exog
    J = len(cats)                       # number of ordered categories
    n_thr = J - 1                       # number of free cutpoints

    # --- exact analytical observation scores in Stata's natural parameterization
    #     params_nat = (β_1..β_p, cut1..cut_{J-1}) with cutpoints cumulative.
    pdf = model.pdf
    # natural cumulative cutpoints
    nat = np.asarray(model.transform_threshold_params(params), dtype=float)
    thr = nat[1:-1]                     # cut1..cut_{J-1}
    xb = model.exog @ params[:p_exog]
    codes = np.asarray(model.endog, dtype=int)   # 0..J-1
    P = np.asarray(model.predict(params, which="prob"), dtype=float)  # n x J

    a = thr[None, :] - xb[:, None]      # a[i, m] = cut_{m+1} - x_i'β
    f = pdf(a)                          # latent PDF at the bounds
    S_beta = np.zeros((n, p_exog))
    S_thr = np.zeros((n, n_thr))
    for i in range(n):
        j = int(codes[i]) + 1           # actual category, 1-indexed
        Pj = P[i, j - 1]
        fa_low = f[i, j - 2] if j - 2 >= 0 else 0.0       # f(cut_{j-1} - xβ)
        fa_up = f[i, j - 1] if j - 1 < n_thr else 0.0     # f(cut_j - xβ)
        S_beta[i] = model.exog[i] * (fa_low - fa_up) / Pj
        for m in range(1, J):
            val = 0.0
            if m == j:
                val += f[i, m - 1]
            if m == j - 1:
                val -= f[i, m - 1]
            S_thr[i, m - 1] = val / Pj
    S_nat = np.hstack([S_beta, S_thr])  # n x k_nat

    Jmat = _threshold_jacobian(params, p_exog, J)
    # bread in the natural (Stata) parameterization
    bread_nat = Jmat @ bread @ Jmat.T

    # --- weights
    if cov_type == "HC0":
        w = np.ones(n)
    elif cov_type == "HC1":
        # Stata vce(robust) small-sample normalization: n/(n-1)
        w = np.full(n, n / (n - 1))
    elif cov_type in ("HC2", "HC3"):
        h = np.einsum("ni,ij,jn->n", S_nat, bread_nat, S_nat.T)
        if cov_type == "HC2":
            w = 1.0 / (1.0 - h)
        else:
            w = 1.0 / (1.0 - h) ** 2
    else:  # pragma: no cover - guarded by validate_cov_type
        raise SpecificationError(f"Unsupported cov_type for sandwich: {cov_type}")

    meat = (S_nat * w[:, None]).T @ S_nat
    return bread_nat @ meat @ bread_nat


def _stats_norm_sf(x: np.ndarray) -> np.ndarray:
    from scipy import stats as _st
    return _st.norm.sf(x)


def _stats_norm_ppf(q: float) -> float:
    from scipy import stats as _st
    return float(_st.norm.ppf(q))


def ologit(
    formula: str,
    data: pd.DataFrame,
    *,
    vcov: str | None = None,
    collinear: str = "drop",
) -> OrderedResult:
    """Estimate an ordered logit (proportional-odds) model.

    Wraps ``statsmodels.miscmodels.ordinal_model.OrderedModel`` with the
    ``logit`` link, polished to match Stata ``ologit`` and R ``MASS::polr``
    (``method = "logistic"``) to a numeric tolerance of ``1e-6`` on point
    estimates, cutpoints, and OIM standard errors.

    Parameters
    ----------
    formula : str
        Two-sided formula, e.g. ``"y ~ x1 + x2 + x3"``. The left-hand side must
        be an integer-coded ordered variable with at least 3 levels.
    data : pd.DataFrame
        Data containing all formula variables.
    vcov : str, optional
        Standard errors; the vocabulary is shared by every estimator
        and case-insensitive (see :mod:`verimetrics.core.vcov`).
        Default (``None``): HC1 (Stata ``ologit, vce(robust)``).  Also
        ``"iid"`` (OIM), ``"HC0"``–``"HC3"``.

    Returns
    -------
    OrderedResult
        Immutable result with ``.coefficients``, ``.cutpoints``, ``.tidy()``,
        ``.summary()``, ``.predict()`` (class probabilities), and ``.margins()``.

    Examples
    --------
    >>> import verimetrics as vm
    >>> r = vm.ologit("y ~ x1 + x2 + x3", data=df)
    >>> r.tidy(); r.cutpoints; r.predict(type="probs")
    """
    data = prepare_data(data)
    vcov_token = resolve_vcov(
        vcov, estimator="ologit()", accepted={"iid", "HC0", "HC1", "HC2", "HC3"},
    )
    result = _fit_ordered(
        formula, data, distr="logit",
        cov_type={"iid": "nonrobust"}.get(vcov_token, vcov_token),
        collinear=collinear,
    )
    return stamp_sample(stamp_vcov(result, vcov_token), data)


def oprobit(
    formula: str,
    data: pd.DataFrame,
    *,
    vcov: str | None = None,
    collinear: str = "drop",
) -> OrderedResult:
    """Estimate an ordered probit model.

    Wraps ``statsmodels.miscmodels.ordinal_model.OrderedModel`` with the
    ``probit`` link, polished to match Stata ``oprobit`` and R ``MASS::polr``
    (``method = "probit"``) to a numeric tolerance of ``1e-6`` on point
    estimates, cutpoints, and OIM standard errors.

    Parameters
    ----------
    formula : str
        Two-sided formula, e.g. ``"y ~ x1 + x2 + x3"``.
    data : pd.DataFrame
        Data containing all formula variables.
    vcov : str, optional
        Standard errors; the vocabulary is shared by every estimator
        and case-insensitive (see :mod:`verimetrics.core.vcov`).
        Default (``None``): HC1 (Stata ``oprobit, vce(robust)``).  Also
        ``"iid"`` (OIM), ``"HC0"``–``"HC3"``.

    Returns
    -------
    OrderedResult
        Immutable result with ``.coefficients``, ``.cutpoints``, ``.tidy()``,
        ``.summary()``, ``.predict()``, and ``.margins()``.
    """
    data = prepare_data(data)
    vcov_token = resolve_vcov(
        vcov, estimator="oprobit()", accepted={"iid", "HC0", "HC1", "HC2", "HC3"},
    )
    result = _fit_ordered(
        formula, data, distr="probit",
        cov_type={"iid": "nonrobust"}.get(vcov_token, vcov_token),
        collinear=collinear,
    )
    return stamp_sample(stamp_vcov(result, vcov_token), data)
