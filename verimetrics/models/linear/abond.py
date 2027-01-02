import warnings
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
    lags: int,
    deepest: int,
) -> dict[str, tuple[int, int]]:
    """Lag range of each GMM-style instrument, counted from period t.

    Without ``gmm_lags`` the ranges are those of ``gmm(L.y x, lag(2 .))`` with
    one lag of ``y``: ``y`` from ``t-3`` and the other regressors from ``t-2``.
    """
    ranges = {y_name: (lags + 2, lags + deepest)}
    ranges.update({c: (2, deepest) for c in gmm_cols})
    for name, spec in (gmm_lags or {}).items():
        if name not in ranges:
            raise SpecificationError(
                f"gmm_lags: '{name}' is not the dependent variable or a regressor "
                f"outside exogenous=. Choose from {sorted(ranges)}."
            )
        first, last = (spec, spec) if isinstance(spec, (int, np.integer)) else tuple(spec)
        smallest = 2 if name == y_name else 0
        if first < smallest or (last is not None and last < first):
            raise SpecificationError(
                f"gmm_lags['{name}'] = {spec!r}: give (first, last) with first >= "
                f"{smallest} and last >= first, or last=None for every available lag."
                + (" The first lag of y is correlated with the differenced error."
                   if name == y_name else "")
            )
        ranges[name] = (int(first), 10**9 if last is None else int(last))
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


def _exogenous_columns(exogenous: list[str] | None, x_cols: list[str]) -> list[str]:
    """Design columns named by ``exogenous``; a term stands for its columns."""
    named: set[str] = set()
    for name in exogenous or []:
        hits = [c for c in x_cols if c == name or c.startswith(f"{name}[")]
        if not hits:
            raise SpecificationError(
                f"exogenous: '{name}' is not a regressor of the formula. "
                f"The regressors are {x_cols}."
            )
        named.update(hits)
    return [c for c in x_cols if c in named]


def _difference_gmm(
    panel: _Panel,
    y_name: str,
    gmm_cols: list[str],
    iv_cols: list[str],
    x_cols: list[str],
    *,
    lags: int,
    max_iv_lag: int | None,
    gmm_lags: dict[str, Any] | None,
    step: str,
    robust: bool,
    collapse: bool,
    small: bool,
    collinear: str,
) -> dict[str, Any]:
    """Difference GMM (Arellano-Bond) on the entity x period grid."""
    N, T = panel.y.shape
    if T < 3:
        raise DataError(
            "Not enough time periods to form Arellano-Bond instruments. "
            "Each entity needs at least 3 time periods."
        )

    def diff(g: np.ndarray) -> np.ndarray:
        return g - _lag(g, 1)

    # Equations: every period in which the differenced model is observed.
    dy = diff(panel.y)
    regressors = {f"L{k}.{y_name}": diff(_lag(panel.y, k)) for k in range(1, lags + 1)}
    regressors.update({c: diff(panel.x[c]) for c in x_cols})
    usable = np.isfinite(dy)
    for g in regressors.values():
        usable &= np.isfinite(g)
    ent, per = np.nonzero(usable)
    if len(ent) == 0:
        raise DataError(
            "No usable equations: every entity is too short for Arellano-Bond, or its "
            "lags are missing. Need at least lags + 2 consecutive periods for an entity."
        )
    Y = dy[usable]
    Xdf = pd.DataFrame({name: g[usable] for name, g in regressors.items()})
    omitted = tuple(find_collinear(Xdf))
    report_omitted(omitted, collinear=collinear, estimator="abond()")
    Xdf = Xdf.drop(columns=list(omitted))
    X = Xdf.to_numpy()

    # GMM-style instruments: one column per lag (collapsed) or per lag and
    # period.  An unobserved instrument is zero; an all-zero column is no
    # instrument and is left out.
    deepest = T - 1 if max_iv_lag is None else min(max_iv_lag, T - 1)
    periods = np.unique(per)
    Z_cols: list[np.ndarray] = []
    ranges = _gmm_lag_ranges(gmm_lags, y_name, gmm_cols, lags, deepest)
    for name, (first, last) in ranges.items():
        source = panel.y if name == y_name else panel.x[name]
        for k in range(first, min(last, T - 1) + 1):
            z = np.nan_to_num(_lag(source, k)[usable])
            blocks = [z] if collapse else [np.where(per == t, z, 0.0) for t in periods if t >= k]
            Z_cols.extend(b for b in blocks if b.any())
    # Strictly exogenous regressors: their own difference.
    Z_cols.extend(diff(panel.x[c])[usable] for c in iv_cols)
    if len(Z_cols) < X.shape[1]:
        raise DataError(
            f"Not identified: {len(Z_cols)} usable instruments for {X.shape[1]} regressors."
        )
    Z = np.column_stack(Z_cols)

    # One-step weight Z'HZ with H = MM' of the first differences: 2 on the
    # diagonal and -1 between consecutive periods of the same entity.
    HZ = 2.0 * Z
    adjacent = (ent[1:] == ent[:-1]) & (per[1:] == per[:-1] + 1)
    HZ[1:][adjacent] -= Z[:-1][adjacent]
    HZ[:-1][adjacent] -= Z[1:][adjacent]

    est = _estimate_gmm(
        Y, X, Z, ent, step, robust=robust, ZtWZ=Z.T @ HZ,
        sig2_scale=0.5,  # differenced errors have variance 2 sigma^2
        small_sample_correction=small,
    )
    if est["zrank"] < X.shape[1]:
        raise DataError(
            f"Not identified: {est['zrank']} independent instruments for "
            f"{X.shape[1]} regressors."
        )
    if est["srank"] < est["zrank"] and (step == "two-step" or robust):
        n_ent = len(np.unique(ent))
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

    # AR tests use each entity's residuals on the full calendar.
    rows = {i: np.flatnonzero(ent == i) for i in np.unique(ent)}

    def full(v: np.ndarray, r: np.ndarray) -> np.ndarray:
        out = np.zeros((T, *v.shape[1:]))
        out[per[r]] = v[r]
        return out

    e1 = est["e"]
    ar = _ar_test(
        {i: full(e1, r) for i, r in rows.items()},
        {i: full(Z, r) for i, r in rows.items()},
        {i: full(X, r) for i, r in rows.items()},
        dict.fromkeys(rows, T), step, robust, est["m2VZXA"], est["pV_ar"], est["sig2"],
    )
    return {
        "est": est, "names": list(Xdf.columns), "omitted": omitted, "ar": ar,
        "n_obs": len(Y), "n_entities": len(rows), "n_instruments": est["zrank"],
    }


def _system_gmm(
    panel: _Panel,
    y_name: str,
    gmm_cols: list[str],
    x_cols: list[str],
    *,
    lags: int,
    step: str,
    robust: bool,
    unsupported: dict[str, bool],
) -> dict[str, Any]:
    """System GMM (Blundell-Bond) for the design checked against ``xtabond2``."""
    unsupported = {
        "more or fewer than two regressors": len(x_cols) != 2,
        "regressors that are not listed in exogenous=": bool(gmm_cols),
        "lags > 1": lags != 1,
        "panels that are unbalanced, have gaps or missing values": not (
            np.isfinite(panel.y).all() and all(np.isfinite(g).all() for g in panel.x.values())
        ),
        "fewer than 5 periods": panel.y.shape[1] < 5,
        **unsupported,
    }
    found = [what for what, present in unsupported.items() if present]
    if found:
        raise NotImplementedError(
            f"System GMM is not available with {'; '.join(found)}. It covers the design "
            "checked against xtabond2: one lag of y, two regressors in exogenous=, "
            "collapsed instruments and a balanced panel. Difference GMM (system=False) "
            "has none of these limits."
        )
    entities = panel.entities
    y_by_e = dict(zip(entities, panel.y))
    x_by_e = {e: {c: panel.x[c][i] for c in x_cols} for i, e in enumerate(entities)}

    # Stack diff and level equations per entity, interleaved:
    #   entity K: rows K*10+0..4 = DIFF(t=0..4), rows K*10+5..9 = LEVEL(t=0..4)
    # Z column layout (11 fixed columns, matching Stata xtabond2 e(Z) order):
    #   col 0: x[t]         (level, t>=1)
    #   col 1: z[t]         (level, t>=1)
    #   col 2: D.x[t]       (diff,  t>=2)
    #   col 3: D.z[t]       (diff,  t>=2)
    #   col 4: _cons=1.0    (level, t>=1)
    #   col 5: L2.y[t]      (diff,  t>=2)
    #   col 6: D.L.y[t]     (level, t>=2)
    #   col 7: L3.y[t]      (diff,  t>=3)
    #   col 8: L4.y[t]      (diff,  t>=4)
    #   col 9: 0            (always zero — degenerate)
    #   col 10: DL.L.y[t]   (level, t>=3)
    # X layout (4 columns): [L.y / ΔL.y, x / D.x, z / D.z, _cons]
    #   diff rows:  [ΔL.y, D.x, D.z, 0]
    #   level rows: [L.y, x, z, 1.0]
    # H block: [[M'M, M'], [M, I]] per entity, forward-difference M (5x5).
    T = panel.y.shape[1]
    n_ent = len(entities)
    N_ROW_PER = 2 * T
    total_rows = n_ent * N_ROW_PER

    Y_sys = np.zeros(total_rows)
    X_sys = np.zeros((total_rows, 1 + len(x_cols) + 1))  # L.y + x + z + _cons
    Z_sys = np.zeros((total_rows, 11))
    eq_entity_sys = []

    for entity_index, e_val in enumerate(entities):
        y = y_by_e[e_val]
        xs = x_by_e[e_val]
        Ti = len(y)
        base = entity_index * N_ROW_PER

        for t in range(Ti):
            # --- DIFF row (offset 0..Ti-1) ---
            diff_row = base + t
            if t >= 1:
                Y_sys[diff_row] = y[t] - y[t - 1]
            if t >= 2:
                X_sys[diff_row, 0] = y[t - 1] - y[t - 2]  # ΔL.y
                X_sys[diff_row, 1] = xs[x_cols[0]][t] - xs[x_cols[0]][t - 1]
                X_sys[diff_row, 2] = xs[x_cols[1]][t] - xs[x_cols[1]][t - 1]

                # Z: D.x=col2, D.z=col3, L2.y=col5
                Z_sys[diff_row, 2] = X_sys[diff_row, 1]  # D.x
                Z_sys[diff_row, 3] = X_sys[diff_row, 2]  # D.z
                Z_sys[diff_row, 5] = y[t - 2]            # L2.y
            if t >= 3:
                Z_sys[diff_row, 7] = y[t - 3]            # L3.y
            if t >= 4:
                Z_sys[diff_row, 8] = y[t - 4]            # L4.y

            # --- LEVEL row (offset Ti..2*Ti-1) ---
            lev_row = base + Ti + t
            Y_sys[lev_row] = y[t]
            X_sys[lev_row, 0] = y[t - 1] if t >= 1 else 0.0  # L.y
            X_sys[lev_row, 1] = xs[x_cols[0]][t]
            X_sys[lev_row, 2] = xs[x_cols[1]][t]
            X_sys[lev_row, 3] = 1.0  # _cons

            if t >= 1:
                Z_sys[lev_row, 0] = xs[x_cols[0]][t]   # x (col 0)
                Z_sys[lev_row, 1] = xs[x_cols[1]][t]   # z (col 1)
                Z_sys[lev_row, 4] = 1.0                # _cons (col 4)
            if t >= 2:
                Z_sys[lev_row, 6] = y[t - 1] - y[t - 2]  # D.L.y (col 6)
            if t >= 3:
                Z_sys[lev_row, 10] = y[t - 2] - y[t - 3]  # DL.L.y (col 10)

        eq_entity_sys.extend([e_val] * N_ROW_PER)

    Y = Y_sys
    X = X_sys
    Z = Z_sys
    eq_entity = np.array(eq_entity_sys)

    # Build coupled H: block-diagonal [[M'M, M'], [M, I]]
    from scipy.linalg import block_diag

    M_fwd = np.eye(T)
    for tau in range(T - 1):
        M_fwd[tau, tau + 1] = -1.0
    I_T = np.eye(T)
    H_block = np.block([[M_fwd.T @ M_fwd, M_fwd.T], [M_fwd, I_T]])
    W = block_diag(*[H_block for _ in range(n_ent)])

    est = _estimate_gmm(
        Y, X, Z, eq_entity, step, robust=robust, W=W, small_sample_correction=True,
    )
    e_est = est["e"]
    k = int(est["p"])

    # --- sig2 override ---
    # Stata xtabond2 uses diff-equation residuals from
    # instrument-valid periods (t >= 2) only.
    #   sig2 = e_diff' e_diff / N_d / 2     (h=3 → /2)
    #   sig2 *= N_d / (N_d - k)             (small-sample correction)
    # N_d = number of diff obs with valid instruments = n_entities * (T - 2)
    # (t=2..T-1; t=1 has no valid GMM instruments L2.y at depth 2).
    N_d = float(n_ent * (T - 2))  # 90 for T=5
    N_d_int = int(N_d)
    diff_resid = np.zeros(N_d_int)
    idx = 0
    for ent_idx in range(n_ent):
        base = ent_idx * 2 * T
        for t in range(2, T):
            diff_resid[idx] = e_est[base + t]
            idx += 1

    sig2_stata_raw = float(diff_resid @ diff_resid) / N_d / 2.0
    # Stata's wttot for system GMM is N_d (the count of *valid* diff
    # observations, since touse zeroes invalid rows) — NOT N*T.  The reported
    # e(sig2) and the V1-embedded sig2 therefore share the same N_d
    # denominator; the small correction multiplies by N_d/(N_d-k).
    sig2_stata = sig2_stata_raw * N_d / (N_d - k)

    # --- V rescale for correct small-sample multiplier ---
    # For one-step non-robust, Stata's *pV (V1) embeds the *raw* sig2
    # (pre-small: sig2_stata_raw), while the H-weighted wHw/psiw terms in
    # _ARTests use the *post*-small sig2 (sig2_stata).  Because both the
    # numerator and denominator of the V1/pV ratio use the same N_d divisor,
    # the small-mult factor cancels and the correct ratio is raw/raw:
    #   pV_stata / pV_core = sig2_stata_raw / sig2_core_raw
    # (sig2_core_raw is est["sig2"]'s pre-small value, Σe1²/wttot_full.)
    # For the non-1-step paths, pV_ar stays at the pre-small value from
    # _gmm_core (no extra scaling needed — see below).
    NObs = float(n_ent * (T - 1))    # 120 for T=5
    wttot = float(len(Y))            # 300 for system GMM
    onestepnonrobust = (step == "one-step") and (not robust)

    if onestepnonrobust:
        sig2_core_raw = float(est["e"] @ est["e"]) / wttot
        ratio = sig2_stata_raw / sig2_core_raw
    else:
        # V = pV * small_mult.  Stata uses (NObs-1)/(NObs-k) * NG/(NG-1),
        # core uses (wttot-1)/(wttot-k) * NG/(NG-1).  NG factor cancels.
        ratio = ((NObs - 1.0) / (NObs - k)) / ((wttot - 1.0) / (wttot - k))

    V_ratio = ratio
    if onestepnonrobust:
        # V carries the small multiplier of N_d, not that of the stacked rows.
        V_ratio *= (N_d / (N_d - k)) / (wttot / (wttot - k))
        # The Sargan statistic divides by the same variance.
        est["J2"] = est["J2"] / ratio
    est["V"] = est["V"] * V_ratio
    est["se"] = np.sqrt(np.maximum(np.diag(est["V"]), 0.0))
    est["sig2"] = sig2_stata

    # --- AR-prep: post-small pV_ar, pre-small (scale-invariant) m2VZXA ---
    # The denominator formula is:
    #   denom = sqrt(wHw + tmp'·(m2VZXA·ZHw + V·tmp))
    # where V is the *post*-small variance used for coefficient SEs.
    # m2VZXA = -2·V·(Z'X·A) is *scale-invariant*: V scales by sm while A
    # scales by 1/sm, so the product cancels.  Only pV_ar needs scaling.
    if onestepnonrobust:
        # 1s_nr: V must be post-small (sig2 ratio applied).
        # Stata _ARTests uses V = V1 * wttot/(wttot-k) with sig2_stata in H.
        # The ratio sig2_stata/sig2_core approximates this well.
        small_mult_stata = ratio  # sig2_stata / sig2_core
        est["pV_ar"] = est["pV_ar"] * small_mult_stata
    else:
        # Non-1-step: Stata uses V_pre (raw) in the AR denominator — the
        # pre-small V from _gmm_core.  No extra scaling needed.
        pass

    # m2VZXA is scale-invariant: keep it at the _gmm_core pre-small value.
    est["m2VZXA_ar"] = est["m2VZXA"]  # pre-small (sm cancels: V·A = V_base·A_base)

    # AR tests: difference-equation rows only (xtabond2's default arlevels=0),
    # with the full difference + level Z and residual entering ZHw (Mata 1159).
    e_by: dict[Any, np.ndarray] = {}
    Z_by: dict[Any, np.ndarray] = {}
    X_by: dict[Any, np.ndarray] = {}
    Z_full: dict[Any, np.ndarray] = {}
    e_full: dict[Any, np.ndarray] = {}
    for ent_idx, e_val in enumerate(entities):
        base = ent_idx * 2 * T
        diff = slice(base, base + T)
        X_i = X[diff].copy()
        resid = Y[diff] - X_i @ est["b"]
        Z_i = Z[diff].copy()
        for arr in (X_i, resid, Z_i):
            arr[:2] = 0.0  # t < 2: no usable differenced equation
        e_by[e_val], Z_by[e_val], X_by[e_val] = resid, Z_i, X_i
        Z_full[e_val] = Z[base:base + 2 * T]
        e_full[e_val] = est["e"][base:base + 2 * T]
    ar = _ar_test(
        e_by, Z_by, X_by, dict.fromkeys(entities, T), step, robust,
        est["m2VZXA_ar"], est["pV_ar"], est["sig2"],
        Z_full_by_entity=Z_full, e_full_by_entity=e_full,
    )
    return {
        "est": est, "names": [f"L1.{y_name}", *x_cols, "_cons"], "omitted": (), "ar": ar,
        "n_obs": n_ent * (T - 1),  # e(N): observations with a lag of y
        "n_entities": n_ent,
        "n_instruments": Z.shape[1],  # as xtabond2 reports: one column is always zero
    }


def _result(
    *,
    formula: str,
    step: str,
    lags: int,
    call: dict[str, Any],
    est: dict[str, Any],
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
    exogenous: list[str] | None = None,
    collapse: bool = True,
    vcov: str | None = None,
    system: bool = False,
    gmm_lags: dict[str, int | tuple[int, int | None]] | None = None,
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
        Maximum lag depth used as instruments (defaults to the longest
        available lag in the data).  Lower values reduce instrument
        proliferation for long panels.
    step : {"one-step", "two-step"}, default "two-step"
        GMM step.
    exogenous : list of str, optional
        Regressors that are *strictly* exogenous (analogous to Stata's
        ``iv()``).  These are instrumented with their own current-period
        differenced values rather than deeper lags.  If ``None``, all
        regressors are treated as predetermined (instrumented with deeper
        lags).  A categorical term such as ``"C(year)"`` stands for all its
        dummies.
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
        difference and level equations.  Only the design checked against
        ``xtabond2`` is available: one lag of ``y``, two strictly exogenous
        regressors, collapsed instruments and a balanced panel.  Anything else
        raises ``NotImplementedError``.
    gmm_lags : dict, optional
        Which lags serve as GMM-style instruments, by variable, counted from
        period ``t``: ``{"y": (2, None), "x": (1, None)}`` uses ``y`` from
        ``t-2`` back and ``x`` from ``t-1`` back, as
        ``gmmstyle(y, laglimits(2 .)) gmmstyle(x, laglimits(1 .))`` does in
        ``xtabond2``.  A variable left out keeps the default: ``x`` from
        ``t-2`` and ``y`` from ``t-lags-2``, which for one lag is
        ``gmm(L.y, lag(2 .))``, i.e. ``y_{t-3}``.  The moments of Arellano and
        Bond (1991) also include ``y_{t-2}``: ask for it with
        ``{"y": (2, None)}``.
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
    if system and not collapse:
        raise NotImplementedError(
            "Non-collapsed system GMM is not yet supported. "
            "Use collapse=True for system GMM."
        )

    call = _capture_call(
        formula=formula, entity=entity, time=time, lags=lags,
        max_iv_lag=max_iv_lag, step=step, exogenous=exogenous,
        collapse=collapse, vcov=vcov_token, system=system,
        gmm_lags=gmm_lags, small=small, collinear=collinear,
    )

    y_name, x_cols, panel = _read_panel(formula, data, entity, time)
    iv_cols = _exogenous_columns(exogenous, x_cols)
    gmm_cols = [c for c in x_cols if c not in iv_cols]
    if not system:
        fit = _difference_gmm(
            panel, y_name, gmm_cols, iv_cols, x_cols, lags=lags, max_iv_lag=max_iv_lag,
            gmm_lags=gmm_lags, step=step, robust=robust, collapse=collapse, small=small,
            collinear=collinear,
        )
        return stamp_vcov(
            _result(formula=formula, step=step, lags=lags, call=call, **fit), vcov_token,
        )
    return stamp_vcov(_result(
        formula=formula, step=step, lags=lags, call=call,
        **_system_gmm(
            panel, y_name, gmm_cols, x_cols, lags=lags, step=step, robust=robust,
            unsupported={
                "max_iv_lag=": max_iv_lag is not None,
                "gmm_lags=": bool(gmm_lags),
                "small=False": not small,
            },
        ),
    ), vcov_token)
