"""Regression-discontinuity design (sharp and fuzzy).

Two code paths:
  1. **rdrobust backend** (default): delegates to the rdrobust Python package
     for CCT bandwidth selection, separate-side local linear estimation,
     and NN cluster-robust variance.  Requires rdrobust >= 2.0.
   2. **Built-in fallback** (``bandwidth_select='ik'``, ``vce='nn'`` or
      ``'ehw'``): Imbens–Kalyanaraman (CWP05/10) bandwidth, separate-side
      local linear regressions with nearest-neighbour cluster-robust or
      Eicker–Huber–White variance.  No extra dependencies — NN variance is
      implemented natively so parity is not contingent on ``rdrobust``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm as _norm

from verimetrics._version import __version__
from verimetrics.core.base import BaseModel
from verimetrics.core.call_capture import capture_call as _capture_call
from verimetrics.core.vcov import resolve_vcov, stamp_vcov
from verimetrics.errors import SpecificationError
from verimetrics._internal.formula import prepare_data

_Z975 = float(_norm.ppf(0.975))

try:
    from rdrobust import rdrobust as _rdrobust

    _RDROBUST = True
except ImportError:
    _RDROBUST = False

try:
    from rddensity import rddensity as _rddensity

    _RDENSITY = True
except ImportError:
    _RDENSITY = False


class RDResult(BaseModel):
    """Result of a regression-discontinuity design (sharp or fuzzy)."""

    def __init__(
        self,
        *,
        running: str,
        outcome: str,
        cutoff: float,
        treatment: str | None,
        fuzzy: bool,
        bandwidth: float,
        effect: float,
        se: float,
        z_stat: float,
        p_value: float,
        n_left: int,
        n_right: int,
        call: dict[str, Any],
    ) -> None:
        self.running = running
        self.outcome = outcome
        self.cutoff = cutoff
        self.treatment = treatment
        self.fuzzy = fuzzy
        self.bandwidth = bandwidth
        self.effect = effect
        self.se = se
        self.z_stat = z_stat
        self.p_value = p_value
        self.n_left = n_left
        self.n_right = n_right
        self.call = call
        self.timestamp = __import__("datetime").datetime.now()
        self.package_version = __version__
        self._freeze()

    def tidy(self) -> pd.DataFrame:
        return pd.DataFrame({
            "term": ["discontinuity"],
            "estimate": [self.effect],
            "std_error": [self.se],
            "statistic": [self.z_stat],
            "p_value": [self.p_value],
            "conf_low": [self.effect - _Z975 * self.se],
            "conf_high": [self.effect + _Z975 * self.se],
        })

    def summary(self) -> str:
        kind = "Fuzzy" if self.fuzzy else "Sharp"
        return (
            f"            {kind} Regression Discontinuity Results            \n"
            f"==================================================================\n"
            f"  Running variable : {self.running}\n"
            f"  Outcome          : {self.outcome}\n"
            f"  Cutoff           : {self.cutoff}\n"
            f"  Bandwidth (h)    : {self.bandwidth:.4f}\n"
            f"  Observations     : {self.n_left} left / {self.n_right} right\n"
            f"  Discontinuity    : {self.effect:.4f} (se {self.se:.4f}, "
            f"p {self.p_value:.3f})\n"
        )

    def density_test(
        self, data: pd.DataFrame, backend: str = "auto",
        h: float | tuple[float, float] | None = None, **kwargs: Any,
    ) -> "DensityTestResult":
        """McCrary / Cattaneo–Jansson–Ma density (manipulation) test.

        Tests for a discontinuity in the density of the running variable at the
        cutoff — evidence of manipulation (e.g. units sorting around the
        threshold).  Delegates to :func:`density_test` using ``self.running``
        and ``self.cutoff``; the original analysis ``data`` must be supplied
        because the result object does not retain the dataset.

        Parameters
        ----------
        data : pd.DataFrame
            Analysis data (must contain the running variable).
        backend : {"auto", "rddensity", "builtin"}, default "auto"
            ``"rddensity"`` uses the ``rddensity`` package (authors' reference
            implementation); ``"builtin"`` uses the from-source estimator;
            ``"auto"`` picks ``rddensity`` when installed, else ``builtin``.
        h : float or (float, float), optional
            Bandwidth(s).  A scalar applies a common bandwidth; a 2-tuple sets
            ``(h_left, h_right)``.  If ``None``, selected automatically.
        """
        return density_test(
            data, running=self.running, cutoff=self.cutoff, backend=backend, h=h, **kwargs
        )


# ── helpers ──────────────────────────────────────────────────────────────────

def _triangular_kernel(x: np.ndarray, c: float, h: float) -> np.ndarray:
    u = np.abs(x - c) / h
    return (1.0 - u) * (u <= 1.0)


def _wls_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares – returns (beta, resid)."""
    XtWX = X.T @ (w[:, None] * X)
    beta = np.linalg.solve(XtWX, X.T @ (w * y))
    resid = y - X @ beta
    return beta, resid


def _ehw_vcov(X: np.ndarray, w: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """Eicker–Huber–White sandwich variance–covariance."""
    scores = X * resid[:, None]
    meat = scores.T @ (w[:, None] ** 2 * scores)
    XtWX = X.T @ (w[:, None] * X)
    return np.linalg.inv(XtWX) @ meat @ np.linalg.inv(XtWX)


def _nn_adjusted_residuals(x: np.ndarray, y: np.ndarray,
                           matches: int = 3) -> np.ndarray:
    """Nearest-neighbour adjusted residuals for NN variance.

    For each observation *i*, at least ``matches`` nearest neighbours (in the
    running variable) are found, excluding *i* itself.  The adjusted residual
    is::

        r_i = √(J_i / (J_i + 1)) · (y_i − ȳ_{-i})

    where ``J_i`` is the number of neighbours and ``ȳ_{-i}`` their mean.  This
    is ``rdrobust_res(vce="nn")`` of R/Stata rdrobust:

    * a block of tied running values is taken as a whole: *i*'s own ties are
      always neighbours, and a tied block on either side enters all at once, so
      ``J_i`` can exceed ``matches``;
    * two distances count as equal when they differ by no more than
      ``max(d_left, d_right) * sqrt(eps)``, so values on a decimal grid that are
      equidistant on paper are treated as equidistant (both sides enter).

    Ignoring ties (what earlier versions did) gives a different standard error
    whenever the running variable has repeated values, which is common (vote
    margins, test scores, ages).  See methodology/causal/rdd.md.
    """
    n = len(x)
    idx = np.argsort(x, kind="stable")
    x_s = x[idx]
    y_s = y[idx]
    res = np.zeros(n)
    if n < 2:
        return res
    starts = np.flatnonzero(np.r_[True, x_s[1:] != x_s[:-1]])
    lengths = np.diff(np.r_[starts, n])
    dups = np.repeat(lengths, lengths)
    dupsid = np.arange(n) - np.repeat(starts, lengths) + 1
    tol_eps = float(np.sqrt(np.finfo(np.float64).eps))
    cap = min(matches, n - 1)
    for pos in range(n):
        right = int(dups[pos] - dupsid[pos])
        left = int(dupsid[pos] - 1)
        while left + right < cap:
            if pos - left - 1 < 0:
                right += int(dups[pos + right + 1])
            elif pos + right + 1 >= n:
                left += int(dups[pos - left - 1])
            else:
                d_left = x_s[pos] - x_s[pos - left - 1]
                d_right = x_s[pos + right + 1] - x_s[pos]
                tol = max(d_left, d_right) * tol_eps
                if d_left - d_right > tol:
                    right += int(dups[pos + right + 1])
                elif d_right - d_left > tol:
                    left += int(dups[pos - left - 1])
                else:
                    right += int(dups[pos + right + 1])
                    left += int(dups[pos - left - 1])
        lo = pos - left
        hi = pos + right + 1
        Ji = (hi - lo) - 1
        sf = (Ji / (Ji + 1)) ** 0.5
        y_mean = (np.sum(y_s[lo:hi]) - y_s[pos]) / Ji
        res[pos] = sf * (y_s[pos] - y_mean)
    # Unsort to original order
    res_orig = np.empty(n)
    res_orig[idx] = res
    return res_orig


def _nn_vcov(X: np.ndarray, w: np.ndarray, x_running: np.ndarray,
             y: np.ndarray) -> np.ndarray:
    """Nearest-neighbour sandwich variance (``vce='nn'``).

    Uses NN-adjusted residuals (``_nn_adjusted_residuals``) in place of
    standard regression residuals inside a ``Xᵀ W Σ W X`` sandwich,
    where ``Σ = diag(r²)``.  This matches Stata's ``rdrobust`` with
    ``vce(nn)``.
    """
    resid = _nn_adjusted_residuals(x_running, y)
    scores = X * resid[:, None]
    meat = scores.T @ (w[:, None] ** 2 * scores)
    XtWX = X.T @ (w[:, None] * X)
    return np.linalg.inv(XtWX) @ meat @ np.linalg.inv(XtWX)


# ── built-in bandwidth selectors ─────────────────────────────────────────────

def _ik_bandwidth(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """Imbens-Kalyanaraman MSE-optimal bandwidth, triangular kernel.

    The algorithm of Imbens and Kalyanaraman, "Optimal Bandwidth Choice for the
    Regression Discontinuity Estimator", cemmap working paper CWP05/10 (2010),
    Section 4.2, which reproduces every intermediate value the paper prints for
    Lee's (2008) House data (h_opt = 0.3005):

    1. Pilot ``h1 = 1.84 S_X N^(-1/5)``.  Density
       ``f = (N_{h1,-} + N_{h1,+}) / (2 N h1)`` and one conditional variance per
       side, the sample variance (ddof 1) of y on ``[c - h1, c)`` and
       ``[c, c + h1]``.
    2. ``m3 = 6 * g3`` from one cubic in ``x - c`` with a jump at ``c``, fitted
       to the whole sample.  Side pilots
       ``h2_pm = 3.56 (s2_pm / (f max(m3^2, 0.01)))^(1/7) N_pm^(-1/7)``, with
       ``N_pm`` the observations on that side; ``m2_pm`` is twice the quadratic
       coefficient of a quadratic fitted on ``[c - h2_-, c)`` and
       ``[c, c + h2_+]``.
    3. Regularization ``r_pm = 720 s2_pm / (N2_pm h2_pm^4)`` with ``N2_pm`` the
       observations in the pilot window, and
       ``h = 3.4375 ((s2_- + s2_+) / (f ((m2_+ - m2_-)^2 + r_+ + r_-)))^(1/5)
       N^(-1/5)``.

    Footgun: other versions of IK exist.  The NBER working paper (2009, used by
    R ``rdd::IKbandwidth``) pools the two variances and fits the cubic between
    the side medians; R ``rddtools::rdd_bw_ik`` uses 2160 in place of 720
    (giving 0.2939 on Lee's data).  See methodology/causal/rdd.md.
    """
    n = len(x)
    left_all = x < c
    right_all = ~left_all
    n_minus, n_plus = int(left_all.sum()), int(right_all.sum())
    if n_minus < 5 or n_plus < 5:
        raise SpecificationError(
            "rdd(): the Imbens-Kalyanaraman bandwidth needs at least 5 "
            f"observations on each side of the cutoff ({n_minus} left, {n_plus} right)."
        )

    # Step 1: density and conditional variances at the cutoff.
    h1 = 1.84 * float(np.std(x, ddof=1)) * n ** (-1.0 / 5.0)
    in_l = (x >= c - h1) & left_all
    in_r = (x <= c + h1) & right_all
    if in_l.sum() < 2 or in_r.sum() < 2:
        raise SpecificationError(
            "rdd(): too few observations near the cutoff for the "
            "Imbens-Kalyanaraman bandwidth; pass bandwidth= instead."
        )
    f_c = (in_l.sum() + in_r.sum()) / (2.0 * n * h1)
    s2_l = float(np.var(y[in_l], ddof=1))
    s2_r = float(np.var(y[in_r], ddof=1))

    # Step 2: third derivative from a global cubic with a jump, then the
    # second derivative on each side from local quadratics.
    dx = x - c
    Z = np.column_stack([np.ones(n), right_all.astype(float), dx, dx ** 2, dx ** 3])
    m3 = 6.0 * float(np.linalg.lstsq(Z, y, rcond=None)[0][4])
    m3_sq = max(m3 ** 2, 0.01)
    h2_l = 3.56 * (s2_l / (f_c * m3_sq)) ** (1.0 / 7.0) * n_minus ** (-1.0 / 7.0)
    h2_r = 3.56 * (s2_r / (f_c * m3_sq)) ** (1.0 / 7.0) * n_plus ** (-1.0 / 7.0)
    in2_l = (x >= c - h2_l) & left_all
    in2_r = (x <= c + h2_r) & right_all

    def _curvature(sel: np.ndarray) -> float:
        if sel.sum() < 3:
            raise SpecificationError(
                "rdd(): too few observations near the cutoff for the "
                "Imbens-Kalyanaraman bandwidth; pass bandwidth= instead."
            )
        A = np.column_stack([np.ones(int(sel.sum())), dx[sel], dx[sel] ** 2])
        return 2.0 * float(np.linalg.lstsq(A, y[sel], rcond=None)[0][2])

    m2_l, m2_r = _curvature(in2_l), _curvature(in2_r)

    # Step 3: regularization and the final bandwidth.
    r_l = 720.0 * s2_l / (in2_l.sum() * h2_l ** 4)
    r_r = 720.0 * s2_r / (in2_r.sum() * h2_r ** 4)
    C_K = 3.4375  # triangular (edge) kernel
    h = C_K * ((s2_l + s2_r) / (f_c * ((m2_r - m2_l) ** 2 + r_l + r_r))) ** (1.0 / 5.0) \
        * n ** (-1.0 / 5.0)
    return float(h)


# ── built-in separate-side estimation (sharp & fuzzy) ────────────────────────

def _separate_side_estimates(
    xs: np.ndarray, ys: np.ndarray, d: np.ndarray, w: np.ndarray,
    vce: str = "nn",
) -> tuple[float, float, float, float, int, int]:
    """Separate local linear regressions on each side (sharp RDD).

    Returns (effect, se, z_stat, p_value, n_left, n_right).

    When ``vce='nn'``, the nearest-neighbour cluster-robust variance is
    computed on the *pooled* (4-parameter) model — observations from both
    sides are sorted together so that clusters near the cutoff may contain
    observations from either side, matching Stata's ``rdrobust`` convention.
    """
    left, right = d < 0, d >= 0
    n_l, n_r = int(np.sum(left)), int(np.sum(right))

    if n_l < 2 or n_r < 2:
        return np.nan, np.nan, np.nan, np.nan, n_l, n_r

    X_l = np.column_stack([np.ones(n_l), d[left]])
    beta_l, _ = _wls_fit(X_l, ys[left], w[left])
    a_left = float(beta_l[0])

    X_r = np.column_stack([np.ones(n_r), d[right]])
    beta_r, _ = _wls_fit(X_r, ys[right], w[right])
    a_right = float(beta_r[0])

    effect = a_right - a_left

    if vce == "nn":
        # Per-side NN variance, matching Stata's rdrobust vce(nn):
        # NN-adjusted residuals and sandwich are computed independently
        # on each side.
        V_l = _nn_vcov(X_l, w[left], xs[left], ys[left])
        V_r = _nn_vcov(X_r, w[right], xs[right], ys[right])
        se = float(np.sqrt(max(V_l[0, 0] + V_r[0, 0], 0.0)))
    else:
        beta_l, resid_l = _wls_fit(X_l, ys[left], w[left])
        beta_r, resid_r = _wls_fit(X_r, ys[right], w[right])
        V_l = _ehw_vcov(X_l, w[left], resid_l)
        V_r = _ehw_vcov(X_r, w[right], resid_r)
        se = float(np.sqrt(max(V_l[0, 0] + V_r[0, 0], 0.0)))

    z_stat = effect / se if se > 0 else float("nan")
    p_value = 2.0 * (1.0 - _norm.cdf(abs(z_stat))) if se > 0 else float("nan")
    return effect, se, z_stat, p_value, n_l, n_r


def _intercept_influence(
    x: np.ndarray, v: np.ndarray, d: np.ndarray, w: np.ndarray, vce: str,
) -> tuple[float, np.ndarray]:
    """One side's local linear intercept and its influence terms.

    Returns ``(a, psi)`` with ``psi_i = e1' (X'WX)^{-1} x_i w_i r_i``, so the
    intercept's variance is ``sum(psi**2)`` and the covariance of two outcomes
    fitted on the same side is ``sum(psi_a * psi_b)``.  ``r`` is the NN
    residual (``vce="nn"``) or the fit residual (``vce="ehw"``), as in
    rdrobust.
    """
    X = np.column_stack([np.ones(len(d)), d])
    beta, resid = _wls_fit(X, v, w)
    r = _nn_adjusted_residuals(x, v) if vce == "nn" else resid
    invG = np.linalg.inv(X.T @ (w[:, None] * X))
    psi = (X @ invG)[:, 0] * w * r
    return float(beta[0]), psi


def _fuzzy_ratio_estimates(
    xs: np.ndarray, ys: np.ndarray, tr: np.ndarray,
    d: np.ndarray, w: np.ndarray, vce: str = "nn",
) -> tuple[float, float, float, float, int, int]:
    """Fuzzy RDD via ratio of two sharp estimates (reduced-form / first-stage).

    Returns (effect, se, z_stat, p_value, n_left, n_right).

    The standard error is rdrobust's delta method for ``tau = tau_Y / tau_T``::

        V = V_Y / tau_T^2 - 2 tau_Y C_YT / tau_T^3 + tau_Y^2 V_T / tau_T^4

    where ``C_YT`` is the covariance of the reduced form and the first stage,
    summed over the two sides.  Leaving ``C_YT`` out (as earlier versions did)
    overstates the SE when outcome and treatment move together, which is the
    usual case.
    """
    left, right = d < 0, d >= 0
    n_l, n_r = int(np.sum(left)), int(np.sum(right))
    if n_l < 2 or n_r < 2:
        return np.nan, np.nan, np.nan, np.nan, n_l, n_r

    parts = {}
    for name, side in (("l", left), ("r", right)):
        parts["y" + name] = _intercept_influence(xs[side], ys[side], d[side], w[side], vce)
        parts["t" + name] = _intercept_influence(xs[side], tr[side], d[side], w[side], vce)

    tau_y = parts["yr"][0] - parts["yl"][0]
    tau_t = parts["tr"][0] - parts["tl"][0]
    if abs(tau_t) < 1e-12:
        return np.nan, np.nan, np.nan, np.nan, n_l, n_r

    def _cov(a: str, b: str) -> float:
        return float(sum(np.sum(parts[a + s][1] * parts[b + s][1]) for s in ("l", "r")))

    effect = tau_y / tau_t
    var = (_cov("y", "y") / tau_t ** 2
           - 2.0 * tau_y * _cov("y", "t") / tau_t ** 3
           + tau_y ** 2 * _cov("t", "t") / tau_t ** 4)
    se = float(np.sqrt(max(var, 0.0)))
    z_stat = effect / se if se > 0 else float("nan")
    p_value = 2.0 * (1.0 - _norm.cdf(abs(z_stat))) if se > 0 else float("nan")
    return effect, se, z_stat, p_value, n_l, n_r


# ── public API ───────────────────────────────────────────────────────────────

def rdd(
    data: pd.DataFrame,
    *,
    outcome: str,
    running: str,
    cutoff: float,
    treatment: str | None = None,
    fuzzy: bool = False,
    bandwidth: float | None = None,
    bandwidth_select: str = "cct",
    kernel: str = "triangular",
    vcov: str | None = None,
) -> RDResult:
    """Sharp or fuzzy regression-discontinuity design.

    Estimates the discontinuity at ``cutoff`` of the running variable using
    local linear regression with a triangular kernel and, by default, the
    Calonico–Cattaneo–Titiunik MSE-optimal bandwidth and NN cluster-robust
    variance (via the ``rdrobust`` package).

    Parameters
    ----------
    data : pd.DataFrame
        Analysis data.
    outcome : str
        Outcome column.
    running : str
        Running (forcing) variable column.
    cutoff : float
        Discontinuity threshold.
    treatment : str, optional
        Treatment column.  Required for *fuzzy* RDD.
    fuzzy : bool, default False
        If True, treat the running-variable jump as an instrument for the
        treatment (local-linear-IV fuzzy RDD).
    bandwidth : float, optional
        Half-window width.  If ``None``, selected by ``bandwidth_select``.
    bandwidth_select : {"cct", "ik"}, default "cct"
        ``"cct"`` – Calonico–Cattaneo–Titiunik MSE-optimal (requires
        ``rdrobust``); ``"ik"`` – Imbens–Kalyanaraman, as in their cemmap
        working paper CWP05/10 (2010); see ``_ik_bandwidth`` for the versions
        that differ.
    kernel : {"triangular"}, default "triangular"
        Only triangular is supported.
    vcov : {None, "nn", "HC0"}, default None (``"nn"``)
        ``"nn"`` (the default, also selected by ``"robust"``) –
        nearest-neighbour heteroskedasticity-robust variance, rdrobust's
        ``vce(nn)``; ``"HC0"`` (alias ``"ehw"``) – Eicker–Huber–White,
        rdrobust's ``vce(hc0)``.  ``"nn"`` is always available, regardless of
        whether ``rdrobust`` is installed; the built-in path implements it
        independently.

    Returns
    -------
    RDResult
    """
    data = prepare_data(data)
    y = outcome
    vcov_token = resolve_vcov(
        vcov, estimator="rdd()", robust="nn", accepted={"nn", "HC0"},
        extra={"nn": "nn", "ehw": "HC0"},
    )
    vce = {"HC0": "ehw"}.get(vcov_token, vcov_token)
    call = _capture_call(
        y=y, running=running, cutoff=cutoff, treatment=treatment,
        fuzzy=fuzzy, bandwidth=bandwidth, bandwidth_select=bandwidth_select,
        kernel=kernel, vcov=vcov_token,
    )
    for col in [y, running] + ([treatment] if treatment else []):
        if col not in data.columns:
            from verimetrics._internal import errors
            raise errors.missing_column_error(col, data.columns.tolist())
    if fuzzy and treatment is None:
        raise SpecificationError("Fuzzy RDD requires a `treatment` column.")
    if kernel != "triangular":
        raise SpecificationError("Only the triangular kernel is supported.")

    # Like rdrobust, use only rows with the outcome, the running variable and
    # (fuzzy) the treatment observed.
    used = [y, running] + ([treatment] if fuzzy and treatment else [])
    complete = data[used].notna().all(axis=1).to_numpy()
    n_missing = int((~complete).sum())
    if n_missing:
        import warnings as _w
        from verimetrics._internal.errors import rows_dropped_warning
        from verimetrics.errors import RowsDroppedWarning
        missing_cols = [c for c in used if data[c].isna().any()]
        _w.warn(rows_dropped_warning(n_missing, len(data), missing_cols),
                RowsDroppedWarning, stacklevel=2)
        data = data.loc[complete]
    x = data[running].values.astype(float)
    y_vals = data[y].values.astype(float)
    tr_vals = data[treatment].values.astype(float) if fuzzy and treatment else None

    # ── rdrobust backend (CCT bandwidth only) ───────────────────────────────
    # Once CCT is computed by rdrobust, the estimate is returned directly
    # (same results as separate-side + NN).  When rdrobust is absent we
    # fall back to the built-in path which now supports both vce="ehw" and
    # vce="nn" independently.
    _VCE_MAP = {"ehw": "hc0", "nn": "nn"}
    use_rd = _RDROBUST and bandwidth_select == "cct"
    if use_rd:
        rd_vce = _VCE_MAP.get(vce, vce)
        rd = _rdrobust(
            y_vals, x, c=cutoff,
            fuzzy=tr_vals if fuzzy else None,
            h=bandwidth,
            kernel="tri",
            bwselect="" if bandwidth is not None else "mserd",
            vce=rd_vce,
        )
        h = float(rd.bws.iloc[0, 0]) if bandwidth is None else bandwidth
        effect = float(rd.Estimate.iloc[0, 0])
        se = float(rd.se.iloc[0, 0])
        z_stat = effect / se if se > 0 else float("nan")
        p_value = 2.0 * (1.0 - _norm.cdf(abs(z_stat))) if se > 0 else float("nan")
        n_left, n_right = int(rd.N_h[0]), int(rd.N_h[1])

    # ── built-in fallback (IK + NN or EHW) ──────────────────────────────────
    else:
        if bandwidth is not None:
            h = bandwidth
        elif bandwidth_select == "cct":
            # CCT requested but rdrobust not installed: use IK, and say so,
            # because the two bandwidths (and so the estimates) differ.
            import warnings as _w
            _w.warn(
                "rdd(): the CCT bandwidth needs the rdrobust package, which is "
                "not installed, so the Imbens-Kalyanaraman bandwidth is used "
                "instead and results will differ from rdrobust. Install "
                "verimetrics[rd], or pass bandwidth_select='ik' to choose IK "
                "explicitly.",
                UserWarning,
                stacklevel=3,
            )
            h = _ik_bandwidth(x, y_vals, cutoff)
        else:
            h = _ik_bandwidth(x, y_vals, cutoff)

        # Like rdrobust, keep only observations with positive kernel weight:
        # a point at exactly |x - c| = h adds nothing to the fit, and keeping it
        # would count it in n_left/n_right and let it act as a nearest
        # neighbour in the NN variance.
        w_all = _triangular_kernel(x, cutoff, h)
        mask = w_all > 0
        xs = x[mask]
        ys = y_vals[mask]
        w = w_all[mask]
        d = xs - cutoff

        if fuzzy:
            assert tr_vals is not None
            trs = tr_vals[mask]
            effect, se, z_stat, p_value, n_left, n_right = _fuzzy_ratio_estimates(
                xs, ys, trs, d, w, vce=vce,
            )
        else:
            effect, se, z_stat, p_value, n_left, n_right = _separate_side_estimates(
                xs, ys, d, w, vce=vce,
            )

    return stamp_vcov(RDResult(
        running=running, outcome=y, cutoff=cutoff, treatment=treatment,
        fuzzy=fuzzy, bandwidth=float(h), effect=effect, se=se,
        z_stat=z_stat, p_value=p_value, n_left=n_left, n_right=n_right,
        call=call,
    ), vcov_token)


# ── McCrary / Cattaneo–Jansson–Ma density (manipulation) test ─────────────────
# Implements the CJM manipulation test (``rddensity``; Cattaneo, Jansson & Ma,
# 2020, Review of Economics and Statistics).  The reference implementation is the
# authors' own ``rddensity`` (Python ``rddensity`` package and Stata
# ``rddensity``).  The ``backend="rddensity"`` path is a thin wrapper around that
# package; the ``backend="builtin"`` path re-implements the estimator *from
# source* (data centred at the cutoff, empirical-CDF ranks as the outcome,
# combined ``[-h_l, h_r]`` window, unrestricted local-polynomial density
# estimation with the jackknife influence-function variance) so it works without
# the optional dependency while matching Stata ``rddensity`` to machine precision
# when the same bandwidth is supplied.
#
# Unlike McCrary (2008)'s original binned-histogram test, CJM estimates the
# density with a local-polynomial CDF regression and tests
# ``theta = fhat_r - fhat_l`` (the discontinuity in the *level* of the density at
# the cutoff), with SE from the variance of the two one-sided estimates.  The
# estimator below is a faithful transcription of ``rddensity``'s ``__rddensity_fv``
# routine (fitselect="unrestricted"), which is the quantity Stata ``rddensity``
# stores in ``e(f_ql)`` / ``e(f_qr)`` / ``e(se_q)`` / ``e(T_q)`` / ``e(pv_q)``.


def __rddensity_unique(x: np.ndarray) -> dict[str, np.ndarray]:
    """Unique values + frequencies (matches rddensity's __rddensityUnique)."""
    values = np.asarray(x, dtype=float).reshape(-1)
    n = len(values)
    if n == 0:
        return {
            "unique": np.array([]), "freq": np.array([]),
            "indexFirst": np.array([]), "indexLast": np.array([]),
        }
    if n == 1:
        return {
            "unique": values.copy(), "freq": np.array([1]),
            "indexFirst": np.array([0]), "indexLast": np.array([0]),
        }
    unique_mask = np.r_[values[1:] != values[:-1], True]
    unique = values[unique_mask]
    index_last = np.flatnonzero(unique_mask)
    freq = np.diff(np.r_[-1, index_last])
    index_first = index_last - freq + 1
    return {
        "unique": unique, "freq": freq,
        "indexFirst": index_first, "indexLast": index_last,
    }


def _cjm_density_test(
    x: np.ndarray, cutoff: float, hl: float, hr: float,
    kernel: str = "triangular", mass_points: bool = True,
    p: int = 3, s: int = 1, vce: str = "jackknife",
) -> dict[str, float]:
    """Core CJM density-discontinuity estimate (transcribed from rddensity).

    Returns a dict with ``theta`` (fhat_r - fhat_l), ``se`` (jackknife), the two
    one-sided density estimates ``fhat_l`` / ``fhat_r``, the sample sizes
    ``n_left`` / ``n_right`` (total either side) and ``n_eff_left`` /
    ``n_eff_right`` (inside the window), and the bandwidths ``hl`` / ``hr``.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    n = len(x)
    nan = dict(
        theta=float("nan"), se=float("nan"), fhat_l=float("nan"),
        fhat_r=float("nan"), n_left=float("nan"), n_right=float("nan"),
        n_eff_left=float("nan"), n_eff_right=float("nan"), hl=hl, hr=hr,
    )
    if n < 2:
        return nan

    # Centre at the cutoff and rank the empirical CDF (0, 1/(n-1), ..., 1).
    X = np.sort(x) - cutoff
    Y = np.arange(n, dtype=float) / (n - 1.0)
    if mass_points:
        uniq = __rddensity_unique(X)
        Y = np.repeat(Y[uniq["indexLast"]], uniq["freq"])

    # Combined window [-hl, hr]; left points (X<0) precede right points (X>=0)
    # because X is sorted.
    h_mask = (X >= -hl) & (X <= hr)
    Xh = X[h_mask]
    Yh = Y[h_mask]
    nh = len(Xh)
    if nh < 2:
        return nan
    nlh = int(np.sum(Xh < 0))
    nrh = nh - nlh
    nl = int(np.sum(X < 0))
    nr = n - nl

    # Triangular kernel weights.
    W = np.full(nh, np.nan)
    if kernel == "uniform":
        W[0:nlh] = 1.0 / (2.0 * hl)
        W[nlh:nh] = 1.0 / (2.0 * hr)
    elif kernel == "epanechnikov":
        W[0:nlh] = 0.75 * (1.0 - (Xh[0:nlh] / hl) ** 2) / hl
        W[nlh:nh] = 0.75 * (1.0 - (Xh[nlh:nh] / hr) ** 2) / hr
    else:  # triangular
        W[0:nlh] = (1.0 + Xh[0:nlh] / hl) / hl
        W[nlh:nh] = (1.0 - Xh[nlh:nh] / hr) / hr

    # Design matrix: even columns = left polynomial, odd = right polynomial.
    ncol = 2 * p + 2
    Xp = np.zeros((nh, ncol))
    Hp = np.repeat(0.0, ncol)
    for power in range(p + 1):
        Xp[0:nlh, 2 * power] = np.power(Xh[0:nlh] / hl, power)
        Xp[nlh:nh, 2 * power + 1] = np.power(Xh[nlh:nh] / hr, power)
        Hp[2 * power] = np.power(hl, power)
        Hp[2 * power + 1] = np.power(hr, power)
    HpInv = np.diag(1.0 / Hp)
    XpW = Xp * W[:, None]

    try:
        Sinv = np.linalg.inv(XpW.T @ Xp)
    except np.linalg.LinAlgError:
        return nan

    b = (XpW.T @ Yh) @ Sinv @ HpInv
    fhat_l = float(b[2])
    fhat_r = float(b[3])
    theta = fhat_r - fhat_l

    # Jackknife influence-function variance (rddensity's default vce).
    L = np.zeros((nh, ncol))
    if mass_points:
        XUnique = __rddensity_unique(Xh)
        indexUnique = XUnique["indexFirst"]
        freqUnique = XUnique["freq"]
        for jj in range(ncol):
            tail = np.cumsum(np.r_[0.0, XpW[::-1, jj]]) / (n - 1.0)
            L[:, jj] = np.repeat(tail[nh - 1 :: -1][indexUnique], freqUnique)
    else:
        for jj in range(ncol):
            tail = np.cumsum(np.r_[0.0, XpW[::-1, jj]]) / (n - 1.0)
            L[:, jj] = tail[nh - 1 :: -1]
    V = HpInv @ Sinv @ (L.T @ L) @ Sinv @ HpInv
    v_ll = V[2, 2]
    v_rr = V[3, 3]
    v_lr = V[2, 3]
    se = float(np.sqrt(max(v_ll + v_rr - 2.0 * v_lr, 0.0)))

    return dict(
        theta=theta, se=se, fhat_l=fhat_l, fhat_r=fhat_r,
        n_left=float(nl), n_right=float(nr),
        n_eff_left=float(nlh), n_eff_right=float(nrh),
        hl=hl, hr=hr,
    )


def _cjm_bandwidth(
    x: np.ndarray, cutoff: float, kernel: str = "triangular",
    mass_points: bool = True, p: int = 2,
) -> tuple[float, float]:
    """Automatic (h_l, h_r) bandwidth selection.

    Uses ``rddensity``'s ``rdbwdensity`` MSE-DPI selector with the ``comb`` rule
    (median of the each / diff / sum bandwidths) when available — identical to
    what ``rddensity`` itself does — and falls back to a Silverman-style rule per
    side otherwise (clearly an approximation; the validated configuration passes
    ``h`` explicitly).
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    try:
        from rddensity.rdbwdensity import rdbwdensity as _rdbwdensity_fn

        _have = True
    except ImportError:
        _have = False

    if _have:
        try:
            Xc = np.sort(x) - cutoff
            out = _rdbwdensity_fn(
                X=Xc, c=0.0, p=p, kernel=kernel, fitselect="unrestricted",
                vce="jackknife", regularize=True, massPoints=mass_points,
            )
            bw = out.h
            bw_l = float(bw.loc["l", "bw"])
            bw_r = float(bw.loc["r", "bw"])
            bw_d = float(bw.loc["diff", "bw"])
            bw_s = float(bw.loc["sum", "bw"])
            hl = float(np.median([bw_l, bw_d, bw_s]))
            hr = float(np.median([bw_r, bw_d, bw_s]))
            return hl, hr
        except Exception:
            # Cutoff outside the data range, too few observations for the
            # MSE-DPI selector, etc. - fall back to the simple rule below.
            pass

    # Fallback: Silverman-style per side.
    xl = x[x < cutoff]
    xr = x[x >= cutoff]
    nl, nr = len(xl), len(xr)
    sl = float(np.std(xl, ddof=1)) if nl > 1 else 1.0
    sr = float(np.std(xr, ddof=1)) if nr > 1 else 1.0
    hl = 2.0 * 1.06 * sl * (nl ** (-1.0 / 5.0)) if nl > 1 else 0.5
    hr = 2.0 * 1.06 * sr * (nr ** (-1.0 / 5.0)) if nr > 1 else 0.5
    return hl, hr


class DensityTestResult(BaseModel):
    """Result of a McCrary / Cattaneo–Jansson–Ma density (manipulation) test."""

    def __init__(
        self, *, theta: float, se: float, z_stat: float, p_value: float,
        h_left: float, h_right: float,         n_left: int, n_right: int,
        fhat_left: float, fhat_right: float, backend: str, call: dict[str, Any],
    ) -> None:
        self.theta = theta
        self.se = se
        self.z_stat = z_stat
        self.p_value = p_value
        self.h_left = h_left
        self.h_right = h_right
        self.n_left = n_left
        self.n_right = n_right
        self.fhat_left = fhat_left
        self.fhat_right = fhat_right
        self.backend = backend
        self.call = call
        self.timestamp = __import__("datetime").datetime.now()
        self.package_version = __version__
        self._freeze()

    def tidy(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "term": "theta",
            "estimate": self.theta,
            "std_error": self.se,
            "statistic": self.z_stat,
            "p_value": self.p_value,
            "conf_low": self.theta - _Z975 * self.se,
            "conf_high": self.theta + _Z975 * self.se,
            "fhat_left": self.fhat_left,
            "fhat_right": self.fhat_right,
            "h_left": self.h_left,
            "h_right": self.h_right,
            "n_left": self.n_left,
            "n_right": self.n_right,
            "backend": self.backend,
        }])

    def summary(self) -> str:
        return (
            "      Density (Manipulation) Test — Cattaneo–Jansson–Ma      \n"
            "==================================================================\n"
            f"  theta (fhat_r - fhat_l): {self.theta:.6f}\n"
            f"  se                    : {self.se:.6f}\n"
            f"  z                     : {self.z_stat:.4f}\n"
            f"  P>|z|                 : {self.p_value:.4f}\n"
            f"  fhat_left / fhat_right: {self.fhat_left:.6f} / {self.fhat_right:.6f}\n"
            f"  h_left / h_right      : {self.h_left:.6f} / {self.h_right:.6f}\n"
            f"  n_left / n_right      : {int(self.n_left)} / {int(self.n_right)}\n"
            f"  backend               : {self.backend}\n"
        )


def density_test(
    data: pd.DataFrame, *, running: str, cutoff: float,
    backend: str = "auto", h: float | tuple[float, float] | None = None,
    kernel: str = "triangular", mass_points: bool = True,
    p: int = 2, q: int = 3,
) -> DensityTestResult:
    """McCrary / Cattaneco–Jansson–Ma density (manipulation) test for RDD.

    Tests for a discontinuity in the density of the running variable at the
    cutoff.  A discontinuous density (bunching of observations just above or
    below the threshold) is evidence that units may have manipulated their
    position relative to the cutoff, threatening the RDD identifying
    assumption.  This is a diagnostic on the *running variable* — it does not
    use the outcome.

    Two computational paths, matching the project's optional-dependency
    pattern:

    1. **``backend="rddensity"``** (default when the ``rddensity`` package is
       installed): thin wrapper around the authors' reference implementation.
    2. **``backend="builtin"``**: from-source estimator (CJM local-polynomial
       density estimation with jackknife variance), no extra dependency.

    Both paths match Stata ``rddensity`` to machine precision when given the
    same bandwidth.

    Parameters
    ----------
    data : pd.DataFrame
        Analysis data.
    running : str
        Running (forcing) variable column.
    cutoff : float
        Discontinuity threshold.
    backend : {"auto", "rddensity", "builtin"}, default "auto"
        Estimation path.
    h : float or (float, float), optional
        Bandwidth(s).  Scalar = common; 2-tuple = ``(h_left, h_right)``.  If
        ``None``, selected automatically (``rddensity``'s MSE-DPI rule, or a
        Silverman fallback).
    kernel : {"triangular"}, default "triangular"
        Only triangular is supported (matches ``rddensity``).
    mass_points : bool, default True
        Adjust for tied observations (matches ``rddensity``).
    p : int, default 2
        Polynomial order for bandwidth selection.
    q : int, default 3
        Polynomial order for density estimation (bias-correction order).

    Returns
    -------
    DensityTestResult
    """
    data = prepare_data(data)
    call = _capture_call(
        running=running, cutoff=cutoff, backend=backend, h=h,
        kernel=kernel, mass_points=mass_points, p=p, q=q,
    )
    if running not in data.columns:
        from verimetrics._internal import errors

        raise errors.missing_column_error(running, data.columns.tolist())
    if kernel != "triangular":
        raise SpecificationError("Only the triangular kernel is supported.")

    x = data[running].values.astype(float)
    # rddensity drops missing values of the running variable; so does the
    # built-in path (it used to count them on the right of the cutoff).
    n_missing = int(np.isnan(x).sum())
    if n_missing:
        import warnings as _w
        from verimetrics._internal.errors import rows_dropped_warning
        from verimetrics.errors import RowsDroppedWarning
        _w.warn(rows_dropped_warning(n_missing, len(x), [running]),
                RowsDroppedWarning, stacklevel=2)
        x = x[~np.isnan(x)]

    if backend == "rddensity" or (backend == "auto" and _RDENSITY):
        if not _RDENSITY:
            raise RuntimeError(
                "backend='rddensity' requires the `rddensity` package "
                "(pip install verimetrics[rd])."
            )
        rd_kwargs = dict(
            c=cutoff, kernel=kernel, vce="jackknife",
            massPoints=mass_points, p=p, q=q,
        )
        if h is not None:
            rd_kwargs["h"] = h
        rd = _rddensity(x, **rd_kwargs)
        hl = float(rd.h["left"])
        hr = float(rd.h["right"])
        theta = float(rd.hat["diff"])
        se = float(rd.sd_jk["diff"])
        z_stat = float(rd.test["t_jk"])
        p_value = float(rd.test["p_jk"])
        fhat_l = float(rd.hat["left"])
        fhat_r = float(rd.hat["right"])
        n_l = int(rd.n["left"])
        n_r = int(rd.n["right"])
        used = "rddensity"
    else:
        if h is None:
            hl, hr = _cjm_bandwidth(
                x, cutoff, kernel=kernel, mass_points=mass_points, p=p,
            )
        elif isinstance(h, (int, float)):
            hl = hr = float(h)
        else:
            hl, hr = float(h[0]), float(h[1])
        res = _cjm_density_test(
            x, cutoff, hl, hr, kernel=kernel, mass_points=mass_points,
            p=q, s=1, vce="jackknife",
        )
        theta = res["theta"]
        se = res["se"]
        fhat_l = res["fhat_l"]
        fhat_r = res["fhat_r"]
        n_l = int(res["n_left"]) if np.isfinite(res["n_left"]) else 0
        n_r = int(res["n_right"]) if np.isfinite(res["n_right"]) else 0
        z_stat = theta / se if se > 0 else float("nan")
        p_value = 2.0 * (1.0 - _norm.cdf(abs(z_stat))) if se > 0 else float("nan")
        used = "builtin"

    return DensityTestResult(
        theta=theta, se=se, z_stat=z_stat, p_value=p_value,
        h_left=hl, h_right=hr, n_left=n_l, n_right=n_r,
        fhat_left=fhat_l, fhat_right=fhat_r, backend=used, call=call,
    )
