
import numpy as np
import pandas as pd
import statsmodels.api as sm

from verimetrics.core.call_capture import capture_call as _capture_call
from verimetrics.core.vcov import resolve_vcov, stamp_vcov, statsmodels_mle_cov
from verimetrics._internal import errors
from verimetrics._internal.collinear import check_collinear_arg, drop_collinear
from verimetrics.core.meta import stamp_sample, stamp_omitted
from verimetrics.core.results import BinaryResult
from verimetrics.core.cov_type import validate_cov_type
from verimetrics.errors import RowsDroppedWarning
from verimetrics._internal.formula import prepare_data


def probit(
    formula: str,
    data: pd.DataFrame,
    *,
    vcov: str | None = None,
    collinear: str = "drop",
) -> BinaryResult:
    """Estimate a binary probit model.

    Parameters
    ----------
    formula : str
        Two-sided formula string, e.g. ``"y ~ x1 + x2"``.
    data : pd.DataFrame
        Data containing all variables referenced in *formula*.
    vcov : str, optional
        Standard errors; the vocabulary is shared by every estimator
        and case-insensitive (see :mod:`verimetrics.core.vcov`).
        Default (``None``): HC1, the sandwich times N/(N-1) that Stata
        ``probit, vce(robust)`` reports.  Also ``"iid"`` (OIM, Stata's
        default), ``"HC0"`` (plain sandwich), ``"HC1"``.
    collinear : {"drop", "raise"}, default "drop"
        A regressor that is an exact linear combination of earlier ones is
        omitted, as Stata does, and listed in ``result.omitted``;
        ``"raise"`` stops with :class:`~verimetrics.errors.CollinearityError`.

    Returns
    -------
    BinaryResult
        Immutable result object with coefficient arrays and margins.

    Examples
    --------
    >>> import verimetrics as vm
    >>> r = vm.probit("y ~ x1 + x2", data=df)
    >>> r.tidy()
    >>> r.margins()
    """
    data = prepare_data(data)
    vcov_token = resolve_vcov(
        vcov, estimator="probit()", accepted={"iid", "HC0", "HC1"},
    )
    _internal_cov = {"iid": "nonrobust"}.get(vcov_token, vcov_token)
    result = _probit_fit(
        formula=formula,
        data=data,
        cov_type=_internal_cov,
        collinear=collinear,
    )
    return stamp_sample(stamp_vcov(result, vcov_token), data)


def _probit_fit(
    formula: str,
    data: pd.DataFrame,
    cov_type: str = "nonrobust",
    collinear: str = "drop",
) -> BinaryResult:
    call = _capture_call(formula=formula, cov_type=cov_type, model_type="probit")

    cov_type = validate_cov_type(
        cov_type,
        accepted={"nonrobust", "HC0", "HC1", "HC2", "HC3"},
        estimator="probit()",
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

    original_n = len(data)
    dropped = original_n - len(yy)
    if dropped > 0:
        import warnings as _w
        _w.warn(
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

    check_collinear_arg(collinear, "probit()")
    if XX.shape[0] < XX.shape[1]:
        raise errors.too_few_observations_error(*XX.shape)
    XX, omitted = drop_collinear(XX, collinear=collinear, estimator="probit()")

    y_arr = yy.values.ravel()
    X_arr = XX.values

    out_of_range = np.unique(y_arr[(y_arr < 0) | (y_arr > 1)])
    if out_of_range.size:
        raise errors.binary_outcome_error(
            str(yy.columns[0]), "probit()", [v.item() for v in out_of_range],
        )

    _check_collinearity(XX)

    # Stata's vce(robust) is the sandwich times N/(N-1); statsmodels' own
    # "HC1" for ML models is the plain sandwich.  See
    # verimetrics.core.vcov.statsmodels_mle_cov.
    sm_cov, sm_kwds = statsmodels_mle_cov(
        {"nonrobust": "iid"}.get(cov_type, cov_type), len(y_arr),
    )
    fit_kwargs: dict = {"disp": False, "cov_type": sm_cov}
    if sm_kwds:
        fit_kwargs["cov_kwds"] = sm_kwds
    fitted = sm.Probit(y_arr, X_arr).fit(**fit_kwargs)
    errors.check_converged(fitted, "probit()")

    coef_arr = fitted.params
    se_arr = fitted.bse
    z_arr = fitted.tvalues
    p_arr = fitted.pvalues
    conf_arr = fitted.conf_int()

    conf_int = pd.DataFrame(
        {"lower": conf_arr[:, 0], "upper": conf_arr[:, 1]},
        index=XX.columns,
    )

    fitted_values = pd.Series(fitted.predict(X_arr), index=XX.index, name="predicted_proba")

    return stamp_omitted(BinaryResult(
        formula=formula,
        rhs_formula=rhs_formula,
        nobs=int(fitted.nobs),
        df_resid=int(fitted.df_resid),
        df_model=int(fitted.df_model),
        cov_type=cov_type,
        coefficients=pd.Series(coef_arr, index=XX.columns),
        std_errors=pd.Series(se_arr, index=XX.columns),
        z_stats=pd.Series(z_arr, index=XX.columns),
        p_values=pd.Series(p_arr, index=XX.columns),
        conf_int=conf_int,
        llf=float(fitted.llf),
        aic=float(fitted.aic),
        bic=float(fitted.bic),
        pseudo_r2=float(fitted.prsquared),
        fitted=fitted_values,
        call=call,
        model_type="probit",
        _fit=fitted,
    ), omitted)


def _check_collinearity(XX: pd.DataFrame) -> None:
    from numpy.linalg import matrix_rank
    X_vals = XX.values
    if X_vals.shape[0] < X_vals.shape[1]:
        raise errors.too_few_observations_error(*X_vals.shape)
    if matrix_rank(X_vals) < X_vals.shape[1]:
        raise errors.singular_matrix_error()