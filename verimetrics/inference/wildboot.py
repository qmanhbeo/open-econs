"""Wild cluster bootstrap tests (``vm.boottest``).

Implements the wild cluster *restricted* bootstrap (WCR, Cameron, Gelbach and
Miller 2008) for one linear restriction ``beta_j = r`` after ``vm.ols`` or
``vm.fe`` with one-way clustering, following the closed-form algorithm of
Roodman, MacKinnon, Nielsen and Webb (2019), "Fast and wild: Bootstrap
inference in Stata using boottest", *Stata Journal* 19(1).  It reproduces
Stata's ``boottest`` and R's ``fwildclusterboot::boottest``.

With few clusters the usual cluster-robust t-test over-rejects; the WCR
bootstrap p-value is the standard remedy.  With Rademacher weights and
``2**G <= reps`` every sign vector is enumerated, as both reference packages
do, so the p-value is exact and needs no random numbers.

Algorithm (one restriction ``R beta = r``, ``R`` a unit vector):

* fit the restricted model and keep its residuals ``u~``;
* ``a = X (X'X)^{-1} R'`` so that ``R beta*_b - r = sum_g v_bg s_g`` with
  ``s_g = a_g' u~_g``;
* the bootstrap residuals are ``M (u~ o v)``, so the cluster score of
  ``R beta*_b`` is ``sum_h v_bh C_gh`` with
  ``C = diag(s) - A' (X'X)^{-1} B``, ``A_g = X_g' a_g``, ``B_h = X_h' u~_h``;
* ``t*_b = (v_b' s) / sqrt(c * sum_g (C v_b)_g^2)`` with the CRV1 factor
  ``c = G/(G-1) * (N-1)/(N-K)``, and the same formula with ``v = 1`` on the
  unrestricted residuals gives the reported ``t``.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from verimetrics._internal.collinear import within
from verimetrics._internal.rng import as_generator
from verimetrics.core.base import BaseModel
from verimetrics.errors import DataError, SpecificationError


class BootTestResult(BaseModel):
    """Result of :func:`boottest`."""

    def __init__(
        self,
        *,
        param: str,
        r: float,
        t_stat: float,
        p_value: float,
        conf_int: tuple[float, float],
        level: float,
        reps: int,
        enumerated: bool,
        weights: str,
        n_clusters: int,
        cluster: str,
        nobs: int,
        call: dict[str, Any],
    ) -> None:
        self.param = param
        self.r = r
        self.t_stat = t_stat
        self.p_value = p_value
        self.conf_int = conf_int
        self.level = level
        self.reps = reps
        self.enumerated = enumerated
        self.weights = weights
        self.n_clusters = n_clusters
        self.cluster = cluster
        self.nobs = nobs
        self.call = call
        self.vcov_type = "cluster"
        self.vcov_label = f"wild cluster bootstrap ({cluster})"
        self._freeze()

    def tidy(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "term": self.param,
            "null": self.r,
            "statistic": self.t_stat,
            "p_value": self.p_value,
            "conf_low": self.conf_int[0],
            "conf_high": self.conf_int[1],
            "reps": self.reps,
            "n_clusters": self.n_clusters,
        }])

    def summary(self) -> str:
        how = "all sign vectors enumerated" if self.enumerated else f"{self.reps} draws"
        return (
            "Wild cluster restricted bootstrap (WCR)\n"
            "======================================================================\n"
            f"H0:                         {self.param} = {self.r:g}\n"
            f"t statistic (CRV1):         {self.t_stat:.6f}\n"
            f"Bootstrap p-value:          {self.p_value:.6f}\n"
            f"{int(round(self.level * 100))}% confidence interval:    [{self.conf_int[0]:.6f}, {self.conf_int[1]:.6f}]\n"
            f"Clusters:                   {self.n_clusters} ({self.cluster})\n"
            f"Weights:                    {self.weights}, {how}\n"
            "======================================================================\n"
        )


def _weights(G: int, reps: int, kind: str, seed: Any) -> tuple[np.ndarray, bool]:
    if kind == "rademacher":
        if 2 ** G <= reps:
            V = np.array(list(itertools.product((1.0, -1.0), repeat=G)))
            return V, True
        rng = as_generator(seed)
        return rng.choice(np.array([-1.0, 1.0]), size=(reps, G)), False
    if kind == "webb":
        rng = as_generator(seed)
        pts = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
        return rng.choice(pts, size=(reps, G)), False
    if kind == "mammen":
        rng = as_generator(seed)
        s5 = np.sqrt(5.0)
        lo, hi = (1 - s5) / 2, (1 + s5) / 2
        p_lo = (s5 + 1) / (2 * s5)
        draws = np.where(rng.random((reps, G)) < p_lo, lo, hi)
        return draws, False
    raise SpecificationError(
        f"boottest(): weights must be 'rademacher', 'webb' or 'mammen', got {kind!r}."
    )


def boottest(
    result: Any,
    param: str,
    *,
    data: pd.DataFrame,
    cluster: str | None = None,
    r: float = 0.0,
    reps: int = 9999,
    weights: str = "rademacher",
    seed: int | np.random.Generator | None = None,
    level: float = 0.95,
) -> BootTestResult:
    """Wild cluster restricted bootstrap test of ``param = r``.

    Parameters
    ----------
    result : result of :func:`vm.ols` or :func:`vm.fe`
        The fitted model (unweighted).
    param : str
        The coefficient to test, as named in ``result.coefficients``.
    data : pd.DataFrame
        The data the model was fitted on (for the cluster identifiers and,
        after ``fe``, the fixed effects).
    cluster : str, optional
        Cluster column.  Default: the model's ``cluster=``.
    r : float, default 0
        Value of the coefficient under the null.
    reps : int, default 9999
        Bootstrap draws.  With Rademacher weights and ``2**G <= reps`` all
        ``2**G`` sign vectors are used instead, as Stata ``boottest`` and R
        ``fwildclusterboot`` do.
    weights : {"rademacher", "webb", "mammen"}, default "rademacher"
        Bootstrap weight distribution.  Webb's six-point weights are the
        usual choice with fewer than about 10 clusters.
    seed : int or numpy.random.Generator, optional
        Only used when draws are random.
    level : float, default 0.95
        Confidence level of the interval, found by inverting the test.

    Returns
    -------
    BootTestResult
        ``.p_value`` (two-sided, symmetric), ``.t_stat`` (the CRV1 t statistic
        of the original model), ``.conf_int``, ``.reps``, ``.enumerated``.

    Examples
    --------
    >>> m = vm.ols("y ~ x1 + x2", data=df, cluster="state")
    >>> vm.boottest(m, "x1", data=df).p_value
    """
    call = {"param": param, "cluster": cluster, "r": r, "reps": reps,
            "weights": weights, "seed": seed, "level": level}
    if not 0.0 < level < 1.0:
        raise SpecificationError(f"boottest(): level must be between 0 and 1, got {level!r}.")
    X_df = getattr(result, "_X", None)
    if X_df is None or not hasattr(result, "residuals"):
        raise SpecificationError(
            "boottest() works after vm.ols() and vm.fe() for now."
        )
    rcall = vars(result).get("call") or {}
    if rcall.get("weights") is not None:
        raise SpecificationError("boottest(): weighted regressions are not supported yet.")
    if cluster is None:
        cl = rcall.get("cluster")
        if isinstance(cl, (list, tuple)):
            if len(cl) != 1:
                raise SpecificationError("boottest(): give one cluster column.")
            cl = cl[0]
        cluster = cl if isinstance(cl, str) else None
    if cluster is None:
        raise SpecificationError(
            "boottest(): the model was not clustered; pass cluster='<column>'."
        )
    if cluster not in data.columns:
        raise DataError(f"boottest(): cluster column '{cluster}' not found in data.")
    if param not in result.coefficients.index:
        raise SpecificationError(
            f"boottest(): '{param}' is not a coefficient of the model "
            f"({', '.join(map(str, result.coefficients.index))})."
        )

    idx = result.residuals.index
    y = (result.fitted_values + result.residuals).reindex(idx).to_numpy(dtype=float)
    coef_names = [str(c) for c in result.coefficients.index]
    X_full = X_df.reindex(idx)

    fes = rcall.get("fixed_effects") or [
        c for c in (rcall.get("entity"), rcall.get("time")) if isinstance(c, str)
    ]
    if isinstance(fes, str):
        fes = [fes]
    groups: list[np.ndarray] = []
    if fes:
        # Frisch-Waugh-Lovell: partial the fixed effects out of y and X.
        groups = [data.loc[idx, c].to_numpy() for c in fes]
        Xd = within(X_full[coef_names].astype(float), groups)
        y = within(pd.DataFrame({"y": y}, index=idx), groups)["y"].to_numpy()
        X = Xd.to_numpy()
    else:
        X = X_full[coef_names].to_numpy(dtype=float)

    clus = data.loc[idx, cluster].to_numpy()
    codes, _ = pd.factorize(clus)
    G = int(codes.max()) + 1
    if G < 2:
        raise DataError("boottest(): needs at least 2 clusters.")
    N, K = X.shape
    j = coef_names.index(param)

    XtX_inv = np.linalg.inv(X.T @ X)
    a = X @ XtX_inv[:, j]                      # R (X'X)^{-1} X' as an N-vector
    beta = XtX_inv @ (X.T @ y)
    u_hat = y - X @ beta

    def cluster_sums(M: np.ndarray) -> np.ndarray:
        out = np.zeros((G,) + M.shape[1:])
        np.add.at(out, codes, M)
        return out

    c = G / (G - 1) * (N - 1) / (N - K)
    se_hat = float(np.sqrt(c * np.sum(cluster_sums(a * u_hat) ** 2)))

    # Restricted residuals are linear in r: u~(r) = M_o y - r M_o x_j.
    others = [k for k in range(K) if k != j]
    if others:
        Xo = X[:, others]
        proj = np.linalg.lstsq(Xo, np.column_stack([y, X[:, j]]), rcond=None)[0]
        resid = np.column_stack([y, X[:, j]]) - Xo @ proj
        u0, w = resid[:, 0], resid[:, 1]
    else:
        u0, w = y.copy(), X[:, j].copy()
    s0, s1 = cluster_sums(a * u0), cluster_sums(a * w)
    A = cluster_sums(X * a[:, None])                                   # (G, K)
    AXi = A @ XtX_inv

    def first_term(u: np.ndarray, s: np.ndarray) -> np.ndarray:
        # sum_{i in g} a_i [M_D (1_h o u)]_i.  Without fixed effects, or with
        # fixed effects nested in the clusters, M_D keeps 1_h o u inside
        # cluster h and this is diag(s).  Otherwise the fixed-effect
        # projection spreads it across clusters and must be applied.
        if not groups:
            return np.diag(s)
        Z = np.zeros((N, G))
        Z[np.arange(N), codes] = u
        MZ = within(pd.DataFrame(Z), groups).to_numpy()
        return cluster_sums(a[:, None] * MZ)

    C0 = first_term(u0, s0) - AXi @ cluster_sums(X * u0[:, None]).T
    C1 = first_term(w, s1) - AXi @ cluster_sums(X * w[:, None]).T

    V, enumerated = _weights(G, reps, weights, seed)

    def pval(r0: float) -> float:
        t0 = (beta[j] - r0) / se_hat
        num = V @ (s0 - r0 * s1)
        den = np.sqrt(c * np.sum((V @ (C0 - r0 * C1).T) ** 2, axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            tb = np.abs(num / den)
        # Strictly larger, as fwildclusterboot and boottest count; a draw
        # that reproduces |t| up to rounding (the sign vectors +/-1 under
        # enumeration always do) is a tie and does not count.
        return float(np.mean(tb > abs(t0) + 1e-9 * max(1.0, abs(t0))))

    t_stat = float((beta[j] - r) / se_hat)
    p_value = pval(float(r))

    # Confidence interval by test inversion: the values r0 whose p-value is
    # at least 1 - level.  Each endpoint is a jump of the step function
    # p(r0), located by bisection to machine precision.
    alpha = 1.0 - level
    conf_int = (float("nan"), float("nan"))
    if pval(float(beta[j])) >= alpha:
        def endpoint(direction: float) -> float:
            inside, step = float(beta[j]), se_hat
            outside = inside + direction * step
            for _ in range(60):
                if pval(outside) < alpha:
                    break
                inside, step = outside, step * 2
                outside = inside + direction * step
            else:
                return float("inf") * direction
            for _ in range(200):
                mid = 0.5 * (inside + outside)
                if mid in (inside, outside):
                    break
                if pval(mid) >= alpha:
                    inside = mid
                else:
                    outside = mid
            return inside
        conf_int = (endpoint(-1.0), endpoint(1.0))

    return BootTestResult(
        param=param, r=float(r), t_stat=t_stat, p_value=p_value, conf_int=conf_int, level=level,
        reps=int(V.shape[0]), enumerated=enumerated, weights=weights,
        n_clusters=G, cluster=cluster, nobs=N, call=call,
    )


__all__ = ["BootTestResult", "boottest"]
