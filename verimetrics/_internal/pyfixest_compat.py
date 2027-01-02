"""Read fitted pyfixest models the same way on pyfixest 0.60 and 0.70+.

pyfixest 0.70 moved the fitted state of a model from private attributes
(``fit._X``, ``fit._bread``, ``fit._f_statistic``, ``fit._loglik`` ...) to
typed objects (``fit.sandwich``, ``fit.working_state``, ``fit.fitstat``,
``fit.sample_info``).  Every verimetrics estimator that wraps pyfixest reads
fitted state through the helpers below, so the wrappers stay identical across
both releases.  Each helper returns exactly what the 0.60 attribute held;
``tests/non_stata_nor_r/test_pyfixest_compat.py`` pins that equivalence.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _new_api(fit: Any) -> bool:
    """True for pyfixest >= 0.70 fits, which expose ``fit.sample_info``."""
    return hasattr(type(fit), "sample_info") or "sample_info" in dir(fit)


def n_obs(fit: Any) -> int:
    """Number of observations used in estimation (0.60 ``fit._N``)."""
    if _new_api(fit):
        return int(fit.sample_info.n_obs)
    return int(fit._N)


def vcov(fit: Any) -> np.ndarray:
    """Current variance-covariance matrix (0.60 ``fit._vcov``)."""
    if _new_api(fit):
        return np.asarray(fit.variance_covariance.vcov, dtype=float)
    return np.asarray(fit._vcov, dtype=float)


def wald_f(fit: Any) -> float:
    """Joint Wald F of all slope coefficients being zero.

    Equal to 0.60's ``fit._f_statistic`` after the default ``wald_test()``
    that ``pf.feols`` ran at fit time: ``b' pinv(V) b / k`` with the fit's
    own covariance matrix.  0.70 no longer computes it, so it is rebuilt here
    from the coefficients and covariance for both releases.
    """
    b = np.asarray(fit.coef(), dtype=float)
    if b.size == 0:
        return float("nan")
    V = vcov(fit)
    return float(b @ np.linalg.pinv(V) @ b / b.size)


def first_stage_model(fit: Any) -> Any:
    """First-stage model of an IV fit (0.60 ``fit._model_1st_stage``)."""
    if _new_api(fit):
        return fit.first_stage.model
    return fit._model_1st_stage


def first_stage_f(fit: Any) -> float:
    """First-stage F of the excluded instruments (0.60 ``fit._f_stat_1st_stage``)."""
    if _new_api(fit):
        return float(fit.first_stage.diagnostics.f_stat)
    return float(fit._f_stat_1st_stage)


def glm_weighted_design(fit: Any) -> np.ndarray:
    """IRLS-weighted, FE-residualized design of a GLM fit (0.60 ``fit._X``).

    0.60 stored ``sqrt(w) * X_within`` with ``w`` the final IRLS working
    weights; 0.70 stores the two pieces separately.
    """
    if _new_api(fit):
        ws = fit.working_state
        w = np.sqrt(np.asarray(ws.working_weights, dtype=float))
        return w[:, None] * np.asarray(ws.design_within, dtype=float)
    return np.asarray(fit._X, dtype=float)


def bread(fit: Any) -> np.ndarray:
    """Sandwich bread ``(X'WX)^{-1}`` (0.60 ``fit._bread``)."""
    if _new_api(fit):
        return np.asarray(fit.sandwich.bread, dtype=float)
    return np.asarray(fit._bread, dtype=float)


def dropped_positions(fit: Any) -> np.ndarray:
    """Positions of rows pyfixest dropped from the data passed in.

    0.60 splits them: ``fit.na_index`` has the rows dropped for separation and
    ``fit._na_index`` the singleton groups (and rows with missing values).
    0.70's ``dropped_row_index`` has all of them.  Callers pass data without
    missing values (verimetrics drops and reports those rows itself), and on
    such data both releases give the same positions.
    """
    if _new_api(fit):
        return np.array(sorted(fit.sample_info.dropped_row_index), dtype=int)
    singletons = np.array(sorted(getattr(fit, "_na_index", ())), dtype=int)
    return np.union1d(np.asarray(fit.na_index).astype(int), singletons)


def _fitstat(fit: Any, new_name: str, old_name: str) -> float:
    if _new_api(fit):
        value = getattr(fit.fitstat, new_name, None)
    else:
        value = getattr(fit, old_name, None)
    return float("nan") if value is None else float(value)


def loglik(fit: Any) -> float:
    """Log-likelihood of a GLM fit (0.60 ``fit._loglik``); NaN if absent."""
    return _fitstat(fit, "loglik", "_loglik")


def pseudo_r2(fit: Any) -> float:
    """McFadden pseudo R-squared of a GLM fit (0.60 ``fit._pseudo_r2``)."""
    return _fitstat(fit, "pseudo_r2", "_pseudo_r2")


def deviance(fit: Any) -> float:
    """Deviance of a GLM fit (0.60 ``fit.deviance``); NaN if absent."""
    return _fitstat(fit, "deviance", "deviance")


def r2(fit: Any) -> float:
    """R-squared of a linear fit (0.60 ``fit._r2``)."""
    return _fitstat(fit, "r2", "_r2")


def adj_r2(fit: Any) -> float:
    """Adjusted R-squared of a linear fit (0.60 ``fit._adj_r2``)."""
    return _fitstat(fit, "adj_r2", "_adj_r2")


def _supports_bracket_iv() -> bool:
    """pyfixest 0.70 added ``y ~ w + [x ~ z] | fe`` and deprecated the rest."""
    import pyfixest as pf

    major, minor = (int(p) for p in pf.__version__.split(".")[:2])
    return (major, minor) >= (0, 70)


def iv_formula(y_rhs: str, fe_block: str | None, endog: str, instruments: str) -> str:
    """Build a pyfixest IV formula in the syntax the installed release prefers.

    0.60 only understands the fixest-style ``y ~ w | fe | x ~ z``; 0.70 warns
    on it (and plans to remove it) in favour of ``y ~ w + [x ~ z] | fe``.  Both
    give identical estimates.
    """
    if _supports_bracket_iv():
        fml = f"{y_rhs} + [{endog} ~ {instruments}]"
        return f"{fml} | {fe_block}" if fe_block else fml
    iv_block = f"{endog} ~ {instruments}"
    return f"{y_rhs} | {fe_block} | {iv_block}" if fe_block else f"{y_rhs} | {iv_block}"
