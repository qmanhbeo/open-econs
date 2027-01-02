import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from formulaic import Formula
from scipy.stats import chi2 as _chi2
from scipy.stats import norm as _norm

from verimetrics.core.call_capture import capture_call as _capture_call
from verimetrics.core.vcov import resolve_vcov, stamp_vcov
from verimetrics.models._gmm_core import estimate_gmm as _estimate_gmm
from verimetrics.errors import (
    ConventionWarning,
    DataError,
    NumericalWarning,
    SpecificationError,
)
from verimetrics._internal.collinear import check_collinear_arg, find_collinear, report_omitted
from verimetrics._internal.errors import se_from_vcov
from verimetrics._internal.formula import prepare_data


def _time_index(values: pd.Series, name: str) -> np.ndarray:
    """Position of each row on the panel's calendar (0, 1, 2, ...).

    Lags are taken on this calendar, as Stata does after ``xtset``: when a
    period is missing for an entity its lag is missing, rather than being the
    previous *row*.  Whole-number times keep their distances, in units of their
    greatest common divisor (so 1960, 1965, 1970 are consecutive).  Any other
    type (dates, strings) is ranked over the periods seen in the data.
    """
    distinct, codes = np.unique(values.to_numpy(), return_inverse=True)
    numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
    if len(distinct) < 2 or not numeric or not np.all(np.mod(distinct, 1) == 0):
        return np.asarray(codes, dtype=int).ravel()
    whole = distinct.astype("int64")
    step = int(np.gcd.reduce(np.diff(whole)))
    position = (whole - whole[0]) // step
    unseen = int(position[-1]) + 1 - len(distinct)
    if unseen:
        warnings.warn(
            f"abond(): {unseen} period(s) between {whole[0]} and {whole[-1]} are not "
            f"observed for any entity, so lags that cross them are missing. If '{name}' "
            "is a code such as 200112 rather than a count of periods, convert it first "
            "(e.g. to a pandas Period or datetime column).",
            ConventionWarning, stacklevel=4,
        )
    return np.asarray(position[codes], dtype=int).ravel()


def _lag(grid: np.ndarray, k: int) -> np.ndarray:
    """Lag an entity x period array by ``k`` periods, NaN where unavailable."""
    out = np.full_like(grid, np.nan)
    if k < grid.shape[1]:
        out[:, k:] = grid[:, :grid.shape[1] - k]
    return out


def _gmm_lag_ranges(
    gmm_lags: dict[str, Any] | None,
    y_name: str,
    gmm_cols: list[str],
    deepest: int,
    system: bool,
) -> dict[str, list[tuple[int, int]]]:
    """Lag ranges of each GMM-style instrument, counted from period t.

    Without ``gmm_lags`` every variable starts at ``t-2``: for ``y`` the moments
    of Arellano and Bond (1991), for the others those of an endogenous regressor.
    """
    ranges = {c: [(2, deepest)] for c in [y_name, *gmm_cols]}
    for name, spec in (gmm_lags or {}).items():
        if name not in ranges:
            raise SpecificationError(
                f"gmm_lags: '{name}' is not the dependent variable or a regressor "
                f"outside exogenous=. Choose from {sorted(ranges)}."
            )
        parts = [] if spec is None else spec if isinstance(spec, list) else [spec]
        smallest = 2 if name == y_name else 1 if system else 0
        ranges[name] = []
        for part in parts:
            first, last = (part, part) if isinstance(part, (int, np.integer)) else tuple(part)
            if first < smallest or (last is not None and last < first):
                raise SpecificationError(
                    f"gmm_lags['{name}'] = {part!r}: give (first, last) with first >= "
                    f"{smallest} and last >= first, or last=None for every available lag."
                    + (" The first lag of y is correlated with the differenced error."
                       if name == y_name else "")
                )
            ranges[name].append((int(first), 10**9 if last is None else int(last)))
    return ranges


def _build_H_ar(T: int, h: int = 3) -> np.ndarray:
    """T×T H = M'M for the first-difference transform (Mata ``_H(h)``).

    ``h=3`` (difference GMM default): ``M = I(T) - shift(I(T), 1)`` with
    ``M[0,0]=0``, so ``H[0,0]=0`` and ``H`` is tridiagonal with diagonal 2
    (except the last usable position) and off-diagonal -1.
    """
    M = np.eye(T) - np.eye(T, k=1)
    M[0, 0] = 0.0
    return M.T @ M


def _ar_test(
    e_by_entity: dict,
    Z_by_entity: dict,
    X_by_entity: dict,
    T_by_entity: dict,
    step: str,
    robust: bool,
    m2VZXA: np.ndarray,
    pV: np.ndarray,
    sig2: float,
    h: int = 3,
    n_lags: int = 2,
    Z_full_by_entity: dict | None = None,
    e_full_by_entity: dict | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Arellano-Bond AR(1)/AR(2) tests, mirroring Mata ``_ARTests`` (1098-1167).

    Replicates the per-entity sums exactly:

    * two-step / robust (``onestepnonrobust == 0``):
        sum_wwli[i] = Σₜ rᵢₜ·rᵢ,ₜ₋ₗ ;  wHw = Σᵢ sum_wwli[i]²
        ZHw = Σᵢ (Zᵢ'eᵢ)·sum_wwli[i] ;  tmp = Σᵢ Xᵢ'·lag(rᵢ)
        ARz = Σᵢ sum_wwli[i] / √(wHw + tmp'·(m2VZXA·ZHw + V·tmp))
    * one-step non-robust: same numerator, but wHw and ZHw use the H-weighted
        lagged residual (Mata 1144-1154).

    For system GMM, ``Z_full_by_entity`` and ``e_full_by_entity`` provide the
    full 2T (diff + level) instrument matrix and residual per entity.  When
    supplied, the non-1-step ZHw uses the full 2T vectors (Mata line 1159)
    instead of the diff-only subset.

    Operand timing (Mata 549 vs 614): ``m2VZXA`` and ``pV`` are built from the
    *base* (pre-small) variance matrix.  For two-step robust with Windmeijer
    correction, this is V2robust (the Windmeijer-corrected V).  For other cases,
    it is V1 or V2.  The small-sample multiplier is applied in abond() before
    passing these to ``_ar_test``.  ``sig2`` is the *post*-correction value.

    All input vectors (``e_by_entity``, ``Z_by_entity``, ``X_by_entity``) are
    expected to be *full T-length* per entity (T rows, first position
    hard-zeroed) — consistent with Stata's ``*pe`` and ``_ARTests`` conventions.
    """
    onestepnonrobust = (step == "one-step") and (not robust)
    L = next(iter(Z_by_entity.values())).shape[1]
    p = next(iter(X_by_entity.values())).shape[1]
    use_full = (not onestepnonrobust) and (Z_full_by_entity is not None) and (e_full_by_entity is not None)

    out = []
    for lag in range(1, n_lags + 1):
        sum_wwli_total = 0.0
        wHw = 0.0
        ZHw = np.zeros(L)
        tmp = np.zeros(p)
        for ent in e_by_entity:
            T_i = T_by_entity[ent]
            e_ent = e_by_entity[ent]           # full T-length, position 0 hard-zeroed
            wli = np.zeros(T_i)
            wli[lag:] = e_ent[:T_i - lag]       # lag (shift down, zero-fill at top)
            sum_wwli = float(e_ent @ wli)       # Σₜ rₜ · rₜ₋ₗ
            if onestepnonrobust:
                H = _build_H_ar(T_i, h)
                wHw += float(wli @ H @ wli) * sig2
                psiw = H @ wli * sig2
                ZHw += Z_by_entity[ent].T @ psiw
            else:
                wHw += sum_wwli ** 2
                if use_full:
                    assert Z_full_by_entity is not None
                    assert e_full_by_entity is not None
                    ZHw += Z_full_by_entity[ent].T @ e_full_by_entity[ent] * sum_wwli
                else:
                    ZHw += Z_by_entity[ent].T @ e_ent * sum_wwli
            tmp += X_by_entity[ent].T @ wli
            sum_wwli_total += sum_wwli
        denom = np.sqrt(wHw + tmp @ (m2VZXA @ ZHw + pV @ tmp))
        stat = sum_wwli_total / denom if denom > 0 else float("nan")
        pval = float(2.0 * (1.0 - _norm.cdf(abs(stat))))
        out.append((float(stat), pval))
    return (float(out[0][0]), float(out[0][1])), (float(out[1][0]), float(out[1][1]))


class _Panel(NamedTuple):
    """The data on an entity x period grid, NaN where not observed."""

    entities: list[Any]
    y: np.ndarray
    x: dict[str, np.ndarray]


def _read_panel(
    formula: str, data: pd.DataFrame, entity: str, time: str,
) -> tuple[str, list[str], _Panel]:
    """Evaluate the formula and lay it out on the entity x period grid.

    Missing values stay in place.  Dropping the row instead would lose the
    observed variables of that period as lags and instruments.
    """
    for col in (entity, time):
        if col not in data.columns:
            raise SpecificationError(f"Column '{col}' not found in the data.")
    data = data.loc[data[[entity, time]].notna().all(axis=1)]
    mm = Formula(formula).get_model_matrix(data, na_action="ignore")
    y_name = mm.lhs.columns[0]
    x_cols = [c for c in mm.rhs.columns if c != "Intercept"]
    y = mm.lhs[y_name].to_numpy(dtype=float)
    X = mm.rhs[x_cols].to_numpy(dtype=float, copy=True)
    if x_cols:
        # A missing category gives a row of zero dummies, not NaN.
        complete = Formula(formula).get_model_matrix(data, na_action="drop").rhs.index
        silent = ~data.index.isin(complete) & np.isfinite(y) & np.isfinite(X).all(axis=1)
        X[silent] = np.nan

    codes, labels = pd.factorize(data[entity], sort=True)
    period = _time_index(data[time], time)
    if pd.DataFrame({"e": codes, "t": period}).duplicated().any():
        raise DataError(
            f"Repeated values of '{time}' within '{entity}': each entity needs at "
            "most one row per period."
        )
    shape = (len(labels), int(period.max()) + 1 if len(period) else 0)

    def grid(v: np.ndarray) -> np.ndarray:
        out = np.full(shape, np.nan)
        out[codes, period] = np.where(np.isfinite(v), v, np.nan)
        return out

    return y_name, x_cols, _Panel(
        list(labels), grid(y), {c: grid(X[:, j]) for j, c in enumerate(x_cols)},
    )


def _exogenous_columns(
    exogenous: list[str] | dict[str, str] | None, x_cols: list[str], system: bool,
) -> dict[str, str]:
    """Design columns named by ``exogenous``, with the equation they instrument.

    A term such as ``C(year)`` stands for its columns.
    """
    wanted = exogenous if isinstance(exogenous, dict) else dict.fromkeys(exogenous or [], "both")
    named: dict[str, str] = {}
    for name, equation in wanted.items():
        hits = [c for c in x_cols if c == name or c.startswith(f"{name}[")]
        if not hits:
            raise SpecificationError(
                f"exogenous: '{name}' is not a regressor of the formula. "
                f"The regressors are {x_cols}."
            )
        if equation not in ("both", "diff", "level"):
            raise SpecificationError(
                f"exogenous['{name}'] = {equation!r}: choose 'both', 'diff' or 'level'.")
        if equation == "level" and not system:
            raise SpecificationError(
                f"exogenous['{name}'] = 'level' needs system=True: difference GMM has no "
                "level equation.")
        named.update(dict.fromkeys(hits, equation))
    return {c: named[c] for c in x_cols if c in named}


def _dynamic_gmm(
    panel: _Panel,
    y_name: str,
    gmm_cols: list[str],
    iv_cols: dict[str, str],
    x_cols: list[str],
    *,
    system: bool,
    lags: int,
    max_iv_lag: int | None,
    gmm_lags: dict[str, Any] | None,
    step: str,
    robust: bool,
    collapse: bool,
    small: bool,
    collinear: str,
) -> dict[str, Any]:
    """Difference GMM, or system GMM with the level equation added below it.

    Rows are the usable differenced equations, then (``system``) the usable level
    equations.  ``ent`` and ``per`` locate each row on the entity x period grid.
    """
    N, T = panel.y.shape
    if T < 3:
        raise DataError(
            "Not enough time periods to form Arellano-Bond instruments. "
            "Each entity needs at least 3 time periods."
        )

    def diff(g: np.ndarray) -> np.ndarray:
        return g - _lag(g, 1)

    regressors = {f"L{k}.{y_name}": _lag(panel.y, k) for k in range(1, lags + 1)}
    regressors.update(panel.x)
    transforms: list[Callable[[np.ndarray], np.ndarray]] = [diff]
    if system:
        transforms.append(lambda g: g)
    rows = []
    for f in transforms:
        usable = np.isfinite(f(panel.y))
        for g in regressors.values():
            usable &= np.isfinite(f(g))
        rows.append(usable)
    if not rows[0].any():
        raise DataError(
            "No usable equations: every entity is too short for Arellano-Bond, or its "
            "lags are missing. Need at least lags + 2 consecutive periods for an entity."
        )
    ent, per = (np.concatenate(v) for v in zip(*(np.nonzero(u) for u in rows)))
    level = np.repeat([False, True][:len(rows)], [int(u.sum()) for u in rows])

    def stack(g: np.ndarray) -> np.ndarray:
        return np.concatenate([f(g)[u] for f, u in zip(transforms, rows)])

    Y = stack(panel.y)
    Xdf = pd.DataFrame({name: stack(g) for name, g in regressors.items()})
    if system:
        Xdf.insert(0, "_cons", level.astype(float))  # first: a dummy gives way to it
    omitted = tuple(find_collinear(Xdf))
    report_omitted(omitted, collinear=collinear, estimator="abond()")
    Xdf = Xdf.drop(columns=list(omitted))
    Xdf = Xdf[[c for c in Xdf.columns if c != "_cons"] + ["_cons"] * system]
    X = Xdf.to_numpy()

    # GMM-style instruments.  Differenced equation: the levels of each lag in the
    # range.  Level equation: the difference one period after the range starts;
    # deeper ones are redundant given the differenced equation.  One column per
    # lag (collapsed) or per lag and period.  An unobserved instrument is zero,
    # and an all-zero column is no instrument.
    deepest = T - 1 if max_iv_lag is None else min(max_iv_lag, T - 1)
    Z_cols: list[np.ndarray] = []

    def add(values: np.ndarray, equation: bool) -> None:
        here = level == equation
        z = np.where(here, np.nan_to_num(values[ent, per]), 0.0)
        blocks = [z] if collapse else [np.where(per == t, z, 0.0) for t in np.unique(per[here])]
        Z_cols.extend(b for b in blocks if b.any())

    ranges = _gmm_lag_ranges(gmm_lags, y_name, gmm_cols, deepest, system)
    for name, parts in ranges.items():
        source = panel.y if name == y_name else panel.x[name]
        for first, last in parts:
            for k in range(first, min(last, T - 1) + 1):
                add(_lag(source, k), False)
            if system:
                add(_lag(diff(source), first - 1), True)
    # Strictly exogenous regressors: their difference, and their level, each in
    # its own equation.
    for c, equation in iv_cols.items():
        v = stack(panel.x[c])
        if equation in ("both", "diff"):
            Z_cols.append(np.where(level, 0.0, v))
        if system and equation in ("both", "level"):
            Z_cols.append(np.where(level, v, 0.0))
    if system:
        Z_cols.append(level.astype(float))
    if len(Z_cols) < X.shape[1]:
        raise DataError(
            f"Not identified: {len(Z_cols)} usable instruments for {X.shape[1]} regressors."
        )
    Z = np.column_stack(Z_cols)

    # One-step weight Z'HZ, H the covariance of the stacked errors when those in
    # levels are iid: 2 and -1 within the differenced equation, 1 and -1 between
    # the two.  Written in the level errors e, a difference is e_t - e_(t-1), so
    # Z'HZ = U'U with U collecting the coefficient of each e_(i,t).
    U = np.zeros((N * T, Z.shape[1]))
    cell = ent * T + per
    np.add.at(U, cell, Z)
    np.add.at(U, cell[~level] - 1, -Z[~level])

    est = _estimate_gmm(Y, X, Z, ent, step, robust=robust, ZtWZ=U.T @ U)
    if est["zrank"] < X.shape[1]:
        raise DataError(
            f"Not identified: {est['zrank']} independent instruments for "
            f"{X.shape[1]} regressors."
        )
    n_ent = len(np.unique(ent))
    if est["srank"] < est["zrank"] and (step == "two-step" or robust):
        affected = (
            "The two-step estimates and the Hansen test rest" if step == "two-step"
            else "The Hansen test rests (the one-step estimates do not)"
        )
        warnings.warn(
            f"abond(): {est['zrank']} instruments for {n_ent} entities make the two-step "
            f"weighting matrix singular. {affected} on a generalised inverse and "
            "should not be relied on. Use fewer instruments (collapse=True, max_iv_lag=, "
            "gmm_lags=).",
            NumericalWarning, stacklevel=3,
        )
    _rescale(est, level, classical_one_step=step == "one-step" and not robust,
             n_ent=n_ent, small=small)

    # AR tests: the differenced equation's residuals, on the full calendar.
    e = est["e"]
    tests: dict[str, dict[int, np.ndarray]] = {k: {} for k in ("e", "Z", "X", "Z_all", "e_all")}
    for i in np.unique(ent):
        own = np.flatnonzero(ent == i)
        d = own[~level[own]]
        for key, v in (("e", e), ("Z", Z), ("X", X)):
            full = np.zeros((T, *v.shape[1:]))
            full[per[d]] = v[d]
            tests[key][int(i)] = full
        tests["Z_all"][int(i)], tests["e_all"][int(i)] = Z[own], e[own]
    ar = _ar_test(
        tests["e"], tests["Z"], tests["X"], dict.fromkeys(tests["e"], T), step, robust,
        est["m2VZXA"], est["pV_ar"], est["sig2"],
        Z_full_by_entity=tests["Z_all"], e_full_by_entity=tests["e_all"],
    )
    return {
        "est": est, "names": list(Xdf.columns), "omitted": omitted, "ar": ar, "system": system,
        # xtabond2's e(N): the observations of the level equation when there is one
        "n_obs": int(level.sum()) if system else len(Y),
        "n_entities": n_ent, "n_instruments": est["zrank"],
    }


def _rescale(
    est: dict[str, Any], level: np.ndarray, *, classical_one_step: bool, n_ent: int, small: bool,
) -> None:
    """Put ``sig2``, the variance and the Sargan statistic on xtabond2's scale.

    ``sig2`` is estimated from the differenced equation alone, whose errors have
    variance ``2 sig2`` (Mata 417: ``ErrorEq`` zeroes the level residuals).  Only
    the classical one-step variance and the Sargan test depend on it; the robust
    and two-step ones do not.  The AR tests take the variance before, and
    ``sig2`` after, the small-sample correction (Mata 419, 562-566, 1111).
    """
    e, k = est["e"], int(est["p"])
    n_diff = int((~level).sum())
    n_obs = int(level.sum()) or n_diff
    sig2 = float(e[~level] @ e[~level]) / 2.0 / n_diff
    V = est["pV_ar"]
    if classical_one_step:
        ratio = sig2 / (float(e @ e) / len(e))
        V = V * ratio
        est["J2"] = est["J2"] / ratio
    est["pV_ar"] = V
    if small:
        V = V * (n_diff / (n_diff - k) if classical_one_step
                 else (n_obs - 1) / (n_obs - k) * n_ent / (n_ent - 1))
        sig2 *= n_diff / (n_diff - k)
    est["V"], est["sig2"] = V, sig2
    est["se"] = se_from_vcov(V, "abond()")


def _result(
    *,
    formula: str,
    step: str,
    lags: int,
    call: dict[str, Any],
    est: dict[str, Any],
    system: bool,
    names: list[str],
    omitted: tuple[str, ...],
    ar: tuple[tuple[float, float], tuple[float, float]],
    n_obs: int,
    n_entities: int,
    n_instruments: int,
) -> Any:
    """Package the estimates as an ``ArellanoBondResult``."""
    from verimetrics.core.panel_results import ArellanoBondResult

    b, se = np.asarray(est["b"]), np.asarray(est["se"])
    # After robust one-step estimation xtabond2 reports the Hansen test of the
    # two-step estimates; the J of one-step estimates has no chi2 distribution.
    dof = int(est["dof_j"])
    J = float(est["J2"])
    z = np.where(se > 0, b / np.where(se > 0, se, 1.0), np.nan)
    return ArellanoBondResult(
        formula=formula,
        coefficients=pd.Series(b, index=names),
        std_errors=pd.Series(se, index=names),
        z_stats=pd.Series(z, index=names),
        p_values=pd.Series(2.0 * (1.0 - _norm.cdf(np.abs(z))), index=names),
        conf_int=pd.DataFrame({"lower": b - 1.96 * se, "upper": b + 1.96 * se}, index=names),
        step=step,
        lags=lags,
        n_entities=n_entities,
        n_obs=n_obs,
        n_instruments=n_instruments,
        zrank=int(est["zrank"]),
        hansen_j=J,
        hansen_j_pvalue=float(_chi2.sf(J, dof)) if dof > 0 else float("nan"),
        hansen_j_dof=dof,
        sig2=float(est["sig2"]),
        ar1_stat=ar[0][0],
        ar1_pvalue=ar[0][1],
        ar2_stat=ar[1][0],
        ar2_pvalue=ar[1][1],
        call=call,
        cov=pd.DataFrame(est["V"], index=names, columns=names),
        omitted=omitted,
        system=system,
    )


def abond(
    formula: str,
    data: pd.DataFrame,
    *,
    entity: str,
    time: str,
    lags: int = 1,
    max_iv_lag: int | None = None,
    step: str = "two-step",
    exogenous: list[str] | dict[str, str] | None = None,
    collapse: bool = True,
    vcov: str | None = None,
    system: bool = False,
    gmm_lags: dict[str, Any] | None = None,
    small: bool = True,
    collinear: str = "drop",
) -> Any:
    """Arellano-Bond / Blundell-Bond dynamic panel-data estimator.

    When ``system=False`` (default), estimates the difference-GMM model of
    Arellano and Bond (1991):

        Δy_it = a_1 Δy_{i,t-1} + b' Δx_it + Δeps_it

    using deeper lags of the dependent variable as GMM instruments.

    When ``system=True``, estimates the system-GMM model of Blundell and Bond
    (1998), stacking the difference and level equations:

        Δy_it = a_1 Δy_{i,t-1} + b' Δx_it + Δeps_it    (diff eq)
         y_it = a_1  y_{i,t-1} + b'  x_it  + mu_i + eps_it  (level eq)

    The level equation uses lagged differences of the dependent variable as
    GMM instruments, and the constant term enters only in the level equation.
    The coupled weighting matrix ``H = [[M'M, M'], [M, I]]`` is used for the
    one-step estimator, matching Stata's ``xtabond2`` convention.

    Parameters
    ----------
    formula : str
        Two-sided formula, e.g. ``"y ~ x1 + x2"``.  The lagged dependent
        variable(s) are added automatically (``lags`` of them); the right-hand
        side lists the additional (predetermined / exogenous) regressors.
    data : pd.DataFrame
        Panel data.
    entity, time : str
        Column names for the panel entity and time indices.
    lags : int, default 1
        Number of own lags of the dependent variable to include.
    max_iv_lag : int, optional
        Deepest lag used as a GMM-style instrument, counted from period ``t``
        (defaults to the longest available lag in the data).  Lower values reduce instrument
        proliferation for long panels.
    step : {"one-step", "two-step"}, default "two-step"
        GMM step.
    exogenous : list of str, or dict, optional
        Regressors that are *strictly* exogenous (analogous to Stata's
        ``iv()``).  These are instrumented with their own current-period
        differenced values rather than deeper lags.  If ``None``, all
        regressors are treated as endogenous (instrumented with their levels
        from ``t-2`` back; for a predetermined regressor ``gmm_lags`` can add
        ``t-1``).  A categorical term such as ``"C(year)"`` stands for all its
        dummies.  With ``system=True`` each serves in both equations: its
        difference in one, its level in the other.  A dict restricts it:
        ``{"C(year)": "level"}`` is ``iv(yr*, equation(level))``, ``"diff"`` the
        opposite.
    collapse : bool, default True
        If True, use collapsed instruments (Roodman 2009): one instrument
        per lag depth rather than per lag depth x time period.  This reduces
        instrument proliferation and mitigates the "too many instruments"
        problem that biases two-step SEs downward in long panels.
    vcov : {None, "robust", "iid"}, default None (robust)
        ``"robust"`` (the default) gives cluster-robust sandwich standard
        errors, Windmeijer-corrected for two-step (Stata ``xtabond2``'s
        ``robust`` option).  ``"iid"`` gives classical GMM standard errors
        σ̂² · (X'Z W Z'X)⁻¹, Stata ``xtabond2``'s default when ``robust`` is
        not specified.
    system : bool, default False
        If True, estimate the system GMM (Blundell-Bond) model, stacking
        difference and level equations.  The level
        equation is instrumented with the first lagged difference of each
        GMM-style variable.  Worth considering when ``y`` is persistent, because
        lagged levels are then weak instruments; it needs the initial deviations
        from the entities' means to be unrelated to those means.
    gmm_lags : dict, optional
        Which lags serve as GMM-style instruments, by variable, counted from
        period ``t``: ``{"y": (2, None), "x": (1, None)}`` uses ``y`` from
        ``t-2`` back and ``x`` from ``t-1`` back, as
        ``gmmstyle(y, laglimits(2 .)) gmmstyle(x, laglimits(1 .))`` does in
        ``xtabond2``.  A variable left out keeps the default, ``t-2`` and back.
        ``None`` gives a variable no instruments of its own, and a list gives it
        several ranges, as several ``gmm()`` options do: ``{"y": [(2, 2), (4, 6)]}``.
        Note that ``xtabond2``'s ``gmm(L.y, lag(a b))`` counts from ``L.y``:
        it is ``{"y": (a + 1, b + 1)}`` here.
    small : bool, default True
        Apply the finite-sample corrections of ``xtabond2``'s ``small`` option.
        ``False`` gives ``xtabond2``'s own default, without them.
    collinear : {"drop", "raise"}, default "drop"
        What to do with regressors that are collinear after differencing.

    Returns
    -------
    ArellanoBondResult

    Notes
    -----
    Lags are calendar lags, as in Stata: a gap in an entity's periods makes the
    lags that cross it missing.  Each variable contributes instruments wherever
    it is observed, also in periods where another variable is missing, and a
    missing instrument is set to zero (Holtz-Eakin, Newey and Rosen 1988).

    Stata reference implementation: ``xtabond2`` package by David Roodman —
    see the `repository
    <https://github.com/droodman/xtabond2/blob/master/xtabond2.ado>`_.
    """
    data = prepare_data(data)
    vcov_token = resolve_vcov(
        vcov, estimator="abond()", robust="robust", accepted={"iid", "robust"},
    )
    robust = vcov_token == "robust"
    if step not in ("one-step", "two-step"):
        raise SpecificationError("step must be 'one-step' or 'two-step'.")
    if lags < 1:
        raise SpecificationError("lags must be >= 1.")
    check_collinear_arg(collinear, "abond()")

    call = _capture_call(
        formula=formula, entity=entity, time=time, lags=lags,
        max_iv_lag=max_iv_lag, step=step, exogenous=exogenous,
        collapse=collapse, vcov=vcov_token, system=system,
        gmm_lags=gmm_lags, small=small, collinear=collinear,
    )

    y_name, x_cols, panel = _read_panel(formula, data, entity, time)
    iv_cols = _exogenous_columns(exogenous, x_cols, system)
    fit = _dynamic_gmm(
        panel, y_name, [c for c in x_cols if c not in iv_cols], iv_cols, x_cols,
        system=system, lags=lags, max_iv_lag=max_iv_lag, gmm_lags=gmm_lags, step=step,
        robust=robust, collapse=collapse, small=small, collinear=collinear,
    )
    return stamp_vcov(
        _result(formula=formula, step=step, lags=lags, call=call, **fit), vcov_token,
    )
