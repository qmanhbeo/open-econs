from collections.abc import Iterable, Sequence
from typing import Any

from verimetrics.errors import CollinearityError, DataError, SpecificationError


def missing_column_error(name: str, available: Sequence[str]) -> DataError:
    available_str = ", ".join(sorted(available))
    return DataError(
        f"Column '{name}' not found in DataFrame. "
        f"Available columns: [{available_str}]"
    )


def cluster_column_error(name: str, available: Sequence[str]) -> DataError:
    available_str = ", ".join(sorted(available))
    return DataError(
        f"Cluster column '{name}' not found in DataFrame. "
        f"Available columns: [{available_str}]"
    )


def non_binary_error(name: str, values: Sequence) -> DataError:
    found = ", ".join(repr(v) for v in values)
    return DataError(
        f"Column '{name}' must be binary (exactly 2 unique non-null values). "
        f"Found {len(values)} unique values: [{found}]"
    )


def binary_outcome_error(name: str, estimator: str, bad_values: Sequence) -> DataError:
    """Raised by logit()/probit() when the outcome has values outside [0, 1].

    Replaces statsmodels' "endog must be in the unit interval", which names
    neither the column nor the values.  Values inside [0, 1] are still passed
    through (statsmodels fits fractional outcomes as quasi-ML), so only inputs
    that already failed are affected.
    """
    shown = ", ".join(repr(v) for v in list(bad_values)[:5])
    more = ", ..." if len(bad_values) > 5 else ""
    return DataError(
        f"{estimator} needs the outcome '{name}' coded 0/1. "
        f"Found {len(bad_values)} distinct value(s) outside [0, 1]: [{shown}{more}]. "
        "Recode it to 0/1 before fitting."
    )


def empty_data_error(original_n: int, dropped: int = 0, cols: list[str] | None = None) -> DataError:
    msg = f"DataFrame has 0 rows after dropping missing values. Started with {original_n} rows"
    if dropped:
        cols_str = ", ".join(cols or ["unknown"])
        msg += f", {dropped} had missing values in: [{cols_str}]"
    msg += "."
    return DataError(msg)


def singular_matrix_error() -> CollinearityError:
    return CollinearityError(
        "Singular design matrix — check for collinear or duplicated variables in your formula."
    )


def columns_with_missing(data: Any, columns: Iterable[Any]) -> list[str]:
    """Return the sorted names in *columns* that hold missing values in *data*.

    Feeds :func:`rows_dropped_warning` and :func:`empty_data_error` so the
    message names the columns that caused rows to drop.  *columns* can be a
    formulaic ``required_variables`` set or a plain list of column names;
    names that are not columns of *data* (e.g. ``np``) are ignored.
    """
    names = {str(c) for c in columns}
    return sorted(c for c in names if c in data.columns and bool(data[c].isna().any()))


def too_few_observations_error(nobs: int, n_params: int) -> DataError:
    """Raised before the rank check when there are fewer rows than parameters.

    With ``nobs < n_params`` the design matrix is always rank deficient, so the
    collinearity message would send users looking for duplicated variables
    when the real cause is too little data (often after missing-value drops).
    A :class:`~verimetrics.errors.DataError` (a ``ValueError``); it was a
    ``RuntimeError`` before 2.0.
    """
    rows = "observation" if nobs == 1 else "observations"
    return DataError(
        f"Too few observations: {nobs} {rows} for {n_params} parameters. "
        "The model needs at least as many complete rows as coefficients; "
        "check for missing values or drop regressors."
    )


def rows_dropped_warning(dropped: int, total: int, cols: list[str]) -> str:
    cols_str = ", ".join(sorted(cols))
    return (
        f"Dropped {dropped} of {total} rows due to missing values in: [{cols_str}]"
    )


class VcovTypeNotSupportedError(SpecificationError):
    """Raised when a covariance type is not supported for the given model.

    This error is raised when a user requests HC2 or HC3 standard errors on a
    model with absorbed fixed effects (FE).  HC2/HC3 apply leverage-based
    corrections (dividing by ``1 - h_ii``) that are statistically invalid once
    fixed effects have been absorbed — the hat-matrix diagonal ``h_ii`` no
    longer reflects the true projection because the FE projection removes
    degrees of freedom in a way that HC2/HC3's pointwise leverage adjustment
    does not account for.

    Use ``vcov="HC1"`` instead, which applies the simpler ``N/(N-K)``
    correction and is valid post-absorption.  For clustered standard errors, use
    ``cluster=...`` instead.
    """

    def __init__(self, vcov: str) -> None:
        msg = (
            f"vcov={vcov!r} is not supported for models with absorbed "
            f"fixed effects. The leverage adjustments in HC2/HC3 are invalid "
            f"once fixed effects are absorbed. Use vcov='HC1' instead "
            f"(or cluster=... for clustered SEs)."
        )
        super().__init__(msg)
        self.vcov = vcov


def check_converged(fitted: Any, estimator: str) -> None:
    """Raise :class:`~verimetrics.errors.ConvergenceError` if a statsmodels
    maximum-likelihood fit reports that it did not converge.

    statsmodels only warns (``ConvergenceWarning``) and returns the last
    iterate, which can look like a normal result.  Stata stops with
    "convergence not achieved" (r(430)), so verimetrics raises instead of
    returning numbers from an unfinished fit.
    """
    from verimetrics.errors import ConvergenceError

    retvals = getattr(fitted, "mle_retvals", None) or {}
    if retvals.get("converged", True) is False:
        iters = retvals.get("iterations")
        done = f" after {iters} iterations" if iters is not None else ""
        raise ConvergenceError(
            f"{estimator}: the likelihood maximisation did not converge{done}. "
            "Common causes are perfect or quasi-perfect prediction of the "
            "outcome by a regressor, regressors on very different scales, or "
            "too few observations for the number of parameters. Check the "
            "data, rescale or drop regressors, and refit."
        )


def se_from_vcov(V: Any, estimator: str, names: Any = None) -> Any:
    """Standard errors from a covariance matrix, without hiding bad variances.

    A variance that is negative only by rounding (within ``1e-10`` of the
    largest variance) is treated as 0.  A clearly negative one, which a
    multi-way cluster or an ill-conditioned sandwich can produce, gives a NaN
    standard error and a :class:`~verimetrics.errors.NumericalWarning`, so it
    is never reported as a misleading 0.
    """
    import warnings

    import numpy as np

    from verimetrics.errors import NumericalWarning

    d = np.asarray(np.diag(np.asarray(V, dtype=float)), dtype=float).copy()
    scale = float(np.nanmax(np.abs(d))) if d.size and np.isfinite(d).any() else 0.0
    bad = d < -1e-10 * scale
    if bad.any():
        if names is not None:
            which = ", ".join(str(n) for n, b in zip(list(names), bad) if b)
        else:
            which = ", ".join(str(i) for i in np.flatnonzero(bad))
        warnings.warn(
            f"{estimator}: the estimated variance of [{which}] is negative, so "
            "its standard error is reported as NaN. This happens with "
            "multi-way clustering or a nearly singular design; consider "
            "one-way clustering or dropping near-collinear regressors.",
            NumericalWarning,
            stacklevel=3,
        )
    d[bad] = np.nan
    d[(~bad) & (d < 0)] = 0.0
    return np.sqrt(d)
