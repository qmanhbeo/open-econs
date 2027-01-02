"""Propensity-score matching (nearest neighbours, with replacement).

Follows Stata's ``teffects psmatch``, including how it treats tied scores: every
observation at the distance of the nearest match is used.  Discrete covariates
give many ties, and picking one of them at random changes the estimate a lot.

On one covariate, the score, the matches of an observation are a *contiguous
range* of the other group sorted by score.  Every sum over matches is then a
difference of two cumulative sums, which keeps ties cheap: with one discrete
covariate, thousands of observations can share a match.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree as _cKDTree
from scipy.stats import norm as _norm
from statsmodels.discrete.discrete_model import Logit as _Logit

from verimetrics._version import __version__
from verimetrics.core.base import BaseModel
from verimetrics.core.call_capture import capture_call as _capture_call
from verimetrics.core.tidy import stata_table
from verimetrics.errors import (
    CollinearityWarning,
    DataError,
    NumericalWarning,
    RowsDroppedWarning,
    SpecificationError,
)
from verimetrics._internal.collinear import find_collinear
from verimetrics._internal.errors import missing_column_error, rows_dropped_warning
from verimetrics._internal.formula import prepare_data

#: Scores closer than this are tied.  It only has to absorb rounding: Stata's
#: published examples rule out 3e-9 and more, where distinct scores merge.
TIE = 1e-12


class _MatchSets(NamedTuple):
    """Matches of each treated observation: ``controls[lo:hi]``."""

    treated: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    controls: np.ndarray


class PSMResult(BaseModel):
    """Result of a propensity-score matching estimation.

    Immutable result with ``.tidy()`` (DataFrame of the treatment effect
    estimate), ``.summary()`` (text), and the standard ``.export()`` /
    ``.to_latex()`` / ``.to_html()`` interface.

    Attributes
    ----------
    effect : float
        Estimated average treatment effect, for *estimand*.
    se : float
        Abadie-Imbens robust standard error.
    z_stat : float
        z-statistic of the effect.
    p_value : float
        Two-sided p-value of the effect.
    conf_int_lower, conf_int_upper : float
        95 % confidence interval bounds.
    n_treated, n_control : int
        Number of treated / control observations in the matching universe.
    n_matched : int
        Number of observations the effect averages over: every matched
        observation for the ATE, every matched treated one for the ATT.
    caliper : float
        Maximum absolute PS difference for a match.
    estimand : str
        ``"ate"`` or ``"att"``.
    max_matches : int
        Largest number of partners one observation was matched to.  Above
        ``n_neighbors`` when scores are tied.
    original_data : pd.DataFrame
        Data on which matching was performed (after dropping missing values and
        optional common-support trimming), with all columns of the input.
    propensity_score : pd.Series
        Estimated scores, indexed like ``original_data``.
    weights : pd.Series
        Weights under which the difference in weighted means is the effect,
        indexed like ``original_data``.  For the ATT: 1 for the treated, and for
        controls the number of times they are used as a match (a control that
        shares a match with others counts for its share).  For the ATE: one plus
        that number, for everyone.  Unmatched observations have weight 0.
    matched : pd.Series
        Boolean mask indexed like ``original_data``: weight above 0.
    """

    def __init__(
        self,
        *,
        effect: float,
        se: float,
        z_stat: float,
        p_value: float,
        conf_int: tuple[float, float],
        n_treated: int,
        n_control: int,
        n_matched: int,
        caliper: float,
        estimand: str,
        call: dict[str, Any],
        original_data: pd.DataFrame,
        treatment: str,
        weights: np.ndarray,
        matched: np.ndarray,
        outcome: str,
        max_matches: int,
        propensity_score: np.ndarray,
        match_sets: _MatchSets,
    ) -> None:
        self.effect = effect
        self.se = se
        self.z_stat = z_stat
        self.p_value = p_value
        self.conf_int_lower = conf_int[0]
        self.conf_int_upper = conf_int[1]
        self.n_treated = n_treated
        self.n_control = n_control
        self.n_matched = n_matched
        self.caliper = caliper
        self.estimand = estimand
        self.call = call
        self.timestamp = __import__("datetime").datetime.now()
        self.package_version = __version__
        self.original_data = original_data
        self._treatment = treatment
        self._weights_arr = weights
        self._matched_arr = matched
        self._outcome = outcome
        self.max_matches = max_matches
        self._ps = propensity_score
        self._match_sets = match_sets
        self._freeze()

    @property
    def weights(self) -> pd.Series:
        return pd.Series(
            self._weights_arr, name="psm_weights",
            index=self.original_data.index,
        )

    @property
    def propensity_score(self) -> pd.Series:
        return pd.Series(self._ps, name="propensity_score", index=self.original_data.index)

    @property
    def matched(self) -> pd.Series:
        return pd.Series(
            self._matched_arr, name="psm_matched",
            index=self.original_data.index,
        )

    def tidy(self) -> pd.DataFrame:
        return pd.DataFrame({
            "term": [self.estimand.upper()],
            "estimate": [self.effect],
            "std_error": [self.se],
            "statistic": [self.z_stat],
            "p_value": [self.p_value],
            "conf_low": [self.conf_int_lower],
            "conf_high": [self.conf_int_upper],
        })

    def summary(self) -> str:
        header = (
            f"              Propensity-Score Matching Results               \n"
            f"================================================================\n"
            f"Estimand:                    {self.estimand}\n"
            f"Caliper:                     {self.caliper}\n"
            f"Matched observations:        {self.n_matched}\n"
            f"Treated:                     {self.n_treated}\n"
            f"Control:                     {self.n_control}\n"
            f"================================================================\n"
        )
        tbl = stata_table(self.tidy(), "z").to_string(index=False)
        return header + tbl + "\n================================================================\n"

    def balance(
        self,
        covariates: list[str] | None = None,
    ) -> pd.DataFrame:
        """Covariate balance table on the matched sample (weighted).

        Delegates to :func:`verimetrics.models.causal.balance.balance`,
        restricting to matched observations and passing the PSM match-
        frequency weights.

        Parameters
        ----------
        covariates : list of str, optional
            Covariates to compare.  If omitted, all numeric columns other
            than the treatment variable are used.

        Returns
        -------
        pd.DataFrame
            Balance table with SMD, variance ratios, and weighted t-tests.
        """
        from verimetrics.models.causal.balance import balance

        m = self._matched_arr
        data = self.original_data.iloc[m].copy()
        _wcol = "_psm_weights_"
        data[_wcol] = self._weights_arr[m]
        return balance(
            data=data,
            treatment=self._treatment,
            covariates=covariates,
            weights=_wcol,
        )

    def sensitivity(
        self,
        outcome: str | None = None,
        gamma_max: float = 6.0,
        gamma_inc: float = 0.1,
    ) -> Any:
        """Rosenbaum bounds sensitivity analysis for the matched sample.

        Takes the difference between each treated observation's outcome and the
        mean outcome of its matches, and delegates to :func:`rosenbaum_bounds`.

        Parameters
        ----------
        outcome : str, optional
            Name of the outcome column.  If None, uses the outcome column
            that was used when fitting the PSM model.
        gamma_max : float, default 6.0
            Maximum value of the sensitivity parameter :math:`\\Gamma`.
        gamma_inc : float, default 0.1
            Step size for the :math:`\\Gamma` grid.

        Returns
        -------
        RosenbaumBoundsResult
        """
        from verimetrics.models.causal.sensitivity import rosenbaum_bounds

        _outcome = outcome if outcome is not None else self._outcome
        y = self.original_data[_outcome].to_numpy(dtype=float)
        treated, lo, hi, controls = self._match_sets
        found = hi > lo
        diffs = (y[treated] - _means(y[controls], lo, hi))[found].tolist()

        if len(diffs) < 2:
            raise RuntimeError(
                "Fewer than 2 matched treated observations. "
                "Cannot compute Rosenbaum bounds."
            )

        return rosenbaum_bounds(
            diffs, gamma_max=gamma_max, gamma_inc=gamma_inc,
        )


def _sums(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Sum of ``v[lo:hi]`` for each range."""
    total = np.concatenate([np.zeros((1, *v.shape[1:])), np.cumsum(v, axis=0)])
    return np.asarray(total[hi] - total[lo])


def _means(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Mean of ``v[lo:hi]`` for each range, 0 for an empty one."""
    centre = float(v.mean())
    n = hi - lo
    return np.where(n > 0, _sums(v - centre, lo, hi) / np.maximum(n, 1) + centre, 0.0)


def _nearest(
    scores: np.ndarray, at: np.ndarray, m: int, caliper: float = np.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """Ranges of sorted *scores* that hold the *m* nearest to each of *at*.

    All ties with the m-th nearest are included.  A range is empty when fewer
    than *m* scores lie within *caliper*.
    """
    n = len(scores)
    m = min(m, n)
    window = np.searchsorted(scores, at)[:, None] + np.arange(-m, m)[None, :]
    inside = (window >= 0) & (window < n)
    distance = np.where(
        inside, np.abs(scores[np.clip(window, 0, n - 1)] - at[:, None]), np.inf)
    reach = np.partition(distance, m - 1, axis=1)[:, m - 1]
    lo = np.searchsorted(scores, at - reach - TIE, side="left")
    hi = np.searchsorted(scores, at + reach + TIE, side="right")
    return lo, np.where(reach <= caliper + TIE, hi, lo)


def _local(
    y: np.ndarray, z: np.ndarray, lo: np.ndarray, hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Variance of y, and covariances of y with each z, within each range."""
    n = (hi - lo).astype(float)
    free = np.maximum(n - 1.0, 1.0)
    sy, sz = _sums(y, lo, hi), _sums(z, lo, hi)
    var = (_sums(y * y, lo, hi) - sy**2 / n) / free
    cov = (_sums(z * y[:, None], lo, hi) - sz * (sy / n)[:, None]) / free[:, None]
    single = n < 2
    return np.where(single, 0.0, var), np.where(single[:, None], 0.0, cov)


def _times_used(lo: np.ndarray, hi: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """How often each position is used as a match, and the same with squares.

    An observation with ``n`` matches gives each ``1/n`` (``1/n**2``).
    """
    n = hi - lo
    found = n > 0
    share = 1.0 / n[found]
    out = []
    for v in (share, share**2):
        step = np.zeros(size + 1)
        np.add.at(step, lo[found], v)
        np.add.at(step, hi[found], -v)
        out.append(np.cumsum(step)[:-1])
    return out[0], out[1]


def _match_on_covariates(
    x: np.ndarray, y: np.ndarray, t: np.ndarray, m: int,
) -> np.ndarray:
    """Mean outcome of the *m* nearest in the other group by covariates.

    Used only in the ATT's standard error.  Stata's distance here is the plain
    Euclidean one: with its published ATET example it gives every digit, and a
    Mahalanobis or variance-scaled distance does not.
    """
    out = np.zeros(len(y))
    for a in (0, 1):
        # Observations with the same covariates have the same matches.
        ask, back = np.unique(x[t == a], axis=0, return_inverse=True)
        have, group = np.unique(x[t != a], axis=0, return_inverse=True)
        count = np.bincount(group.ravel()).astype(float)
        total = np.bincount(group.ravel(), weights=y[t != a])
        k = min(m, len(have))
        tree = _cKDTree(have)
        distance, index = tree.query(ask, k=k)
        distance, index = distance.reshape(len(ask), k), index.reshape(len(ask), k)
        enough = np.cumsum(count[index], axis=1) >= min(m, int(count.sum()))
        reach = distance[np.arange(len(ask)), np.argmax(enough, axis=1)]
        # Relative slack too: squared incomes put the distances near 1e10.
        sets = tree.query_ball_point(ask, reach * (1.0 + 1e-10) + TIE)
        out[t == a] = np.array(
            [total[s].sum() / count[s].sum() for s in sets])[back.ravel()]
    return out


def _estimate(
    *,
    y: np.ndarray,
    t: np.ndarray,
    ps: np.ndarray,
    z: np.ndarray,
    V_gamma: np.ndarray,
    att: bool,
    m: int,
    h: int,
    caliper: float,
) -> dict[str, Any]:
    """Effect and Abadie-Imbens variance, as in Stata's ``teffects psmatch``.

    Formulas: Stata [CAUSAL] teffects nnmatch, *Methods and formulas*, after
    Abadie and Imbens (2006, 2012, 2016).  With ``K`` the times an observation is
    used as a match, ``K'`` the same with squared shares, ``xi2`` the variance of
    the outcome among its *h* nearest in its own group, and N observations
    (N1 treated):

    * ATE: ``sum[(d - tau)^2 + xi2 (K^2 + 2K - K')] / N^2  -  c' V c``
    * ATT: ``sum_treated (d - tau)^2 / N1^2 + sum_controls xi2 (K^2 - K') / N1^2
      - c' V c + g' V g``

    The terms in V, the covariance of the logit coefficients, account for the
    scores being estimated.  For the ATE they always lower the variance.
    """
    n = len(y)
    order = {a: np.flatnonzero(t == a)[np.argsort(ps[t == a], kind="stable")] for a in (0, 1)}
    y_match = np.zeros(n)  # mean outcome of the matches
    n_match = np.zeros(n, dtype=int)
    used, used_sq = np.zeros(n), np.zeros(n)
    sets: dict[int, _MatchSets] = {}
    for a in (0, 1):
        if att and a == 0:
            continue
        mine, other = np.flatnonzero(t == a), order[1 - a]
        lo, hi = _nearest(ps[other], ps[mine], m, caliper)
        y_match[mine] = _means(y[other], lo, hi)
        n_match[mine] = hi - lo
        used[other], used_sq[other] = _times_used(lo, hi, len(other))
        sets[a] = _MatchSets(mine, lo, hi, other)
    counted = n_match > 0
    N = int(counted.sum())
    if N == 0:
        raise DataError("No matches within the caliper. Try a larger caliper.")
    d = (2 * t - 1) * (y - y_match)
    tau = float(d[counted].mean())

    # Neighbourhoods of h observations on the score, by group: y's local variance
    # and its covariance with the covariates.  An observation is its own nearest.
    yc, zc = y - y.mean(), z - z.mean(axis=0)
    xi2 = np.zeros(n)
    cov = {a: np.zeros_like(zc) for a in (0, 1)}
    level = {a: np.zeros(n) for a in (0, 1)}
    for a in (0, 1):  # outcomes of group a, near the observations of group b
        pool = order[a]
        for b in (0, 1):
            at = np.flatnonzero(t == b)
            lo, hi = _nearest(ps[pool], ps[at], h)
            var, cov[a][at] = _local(yc[pool], zc[pool], lo, hi)
            if a == b:
                xi2[at] = var
                if att:  # h neighbours besides the observation itself
                    lo, hi = _nearest(ps[pool], ps[at], h + 1)
                    size = np.maximum(hi - lo - 1, 1)
                    level[a][at] = (_sums(yc[pool], lo, hi) - yc[at]) / size
            else:
                level[a][at] = _means(yc[pool], lo, hi)

    # Below, the logit density f = p(1-p) is multiplied out, so that scores of
    # exactly 0 or 1 cause no division by zero.
    f, p, q = ps * (1.0 - ps), ps[:, None], 1.0 - ps[:, None]
    spread = float(((d - tau)[counted] ** 2).sum())
    if att:
        V = (spread + float((xi2 * (used**2 - used_sq)).sum())) / N**2
        near_z = (2 * t - 1) * (y - _match_on_covariates(z[:, 1:], y, t, m))
        c = (z * (f * (level[1] - level[0] - tau))[:, None]
             + p * q * cov[1] + p**2 * cov[0]).sum(axis=0) / N
        g = (z * (f * (near_z - tau))[:, None]).sum(axis=0) / N
        V += float(g @ V_gamma @ g - c @ V_gamma @ c)
        weights = np.where(t == 1, counted.astype(float), used)
    else:
        V = (spread + float((xi2 * (used**2 + 2 * used - used_sq)).sum())) / N**2
        c = (q * cov[1] + p * cov[0])[counted].sum(axis=0) / N
        V -= float(c @ V_gamma @ c)
        weights = counted + used
    return {"tau": tau, "se": float(np.sqrt(max(V, 0.0))), "n_matched": N,
            "max_matches": int(n_match.max()), "weights": weights, "sets": sets[1]}


def _score_design(
    data: pd.DataFrame, treatment: str, covariates: list[str] | None, formula: str | None,
) -> pd.DataFrame:
    """Covariates of the score model, NaN where missing, without a constant."""
    if formula is None:
        absent = [c for c in covariates or [] if c not in data.columns]
        if absent:
            raise missing_column_error(absent[0], data.columns.tolist())
        return data[covariates].astype(float)
    from formulaic import Formula

    if formula.count("~") != 1:
        raise SpecificationError(
            f"formula must read 'treatment ~ covariates', got {formula!r}.")
    left = formula.split("~")[0].strip()
    if left != treatment:
        raise SpecificationError(
            f"The left side of formula is '{left}' but treatment is '{treatment}'.")
    X = Formula(formula).get_model_matrix(data, na_action="drop").rhs
    X = X.drop(columns=[c for c in X.columns if c == "Intercept"])
    return X.astype(float).reindex(data.index)


def psm(
    data: pd.DataFrame,
    *,
    treatment: str | None = None,
    covariates: list[str] | None = None,
    outcome: str | None = None,
    estimand: str = "ate",
    caliper: float = 1.0,
    common_support: bool = False,
    nn: int = 2,
    formula: str | None = None,
    n_neighbors: int = 1,
) -> PSMResult:
    """Propensity-score matching (nearest neighbours, with replacement).

    Follows Stata's ``teffects psmatch``.  The score is a logit of the treatment
    on the covariates.

    Parameters
    ----------
    data : pd.DataFrame
        Analysis data.  Rows with a missing outcome, treatment or covariate are
        dropped with a warning.
    treatment : str, optional
        Name of the treatment column, coded 0 and 1.  May be left out when
        *formula* names it.
    covariates : list of str, optional
        Variables to include in the PS logit model.  If omitted, all numeric
        columns other than *treatment* and *outcome* are used.
    outcome : str, optional
        Name of the outcome column.  If omitted, the first column other than
        *treatment* is used.
    estimand : {"ate", "att"}, default "ate"
        ``"ate"``: the average effect over everyone.  ``"att"``: the average
        effect on the treated (Stata's ``atet``, also accepted), which matches
        the treated only.
    caliper : float, default 1.0
        Largest difference in scores for a match.  Observations without a match
        within it are left out of the average, and the effect is then the one
        for those that remain (Stata stops with an error instead).
    common_support : bool, default False
        Drop observations whose score is outside the range both groups share.
    nn : int, default 2
        Number of neighbours in the robust standard errors (Stata's
        ``vce(robust, nn(#))``).  Not the number of matches: that is
        *n_neighbors*.
    formula : str, optional
        The score model as a formula, instead of *covariates*:
        ``"treat ~ age + I(age**2) + C(region)"``.
    n_neighbors : int, default 1
        Number of matches per observation (Stata's ``nneighbor(#)``).

    Returns
    -------
    PSMResult
        Immutable result with the effect, its Abadie-Imbens robust standard
        error, z-statistic, p-value and confidence interval.

    Notes
    -----
    **Ties.**  When several observations are equally near, all are used and
    averaged, as in Stata.  Matching is **with replacement**: a control can be
    the match of several treated observations.

    Examples
    --------
    >>> import verimetrics as vm
    >>> r = vm.psm(df, outcome="y", treatment="t", covariates=["x1", "x2"], estimand="att")
    >>> r = vm.psm(df, outcome="y", formula="t ~ x1 + I(x1**2) + x2", estimand="att")
    >>> r.tidy()
    """
    wanted = {"ate": "ate", "att": "att", "atet": "att"}.get(str(estimand).lower())
    if wanted is None:
        raise SpecificationError(f"estimand={estimand!r} is not available; use 'ate' or 'att'.")
    if formula is not None and covariates is not None:
        raise SpecificationError("Pass either covariates= or formula=, not both.")
    if treatment is None:
        if formula is None:
            raise SpecificationError("psm() needs treatment= (or formula='treatment ~ ...').")
        treatment = formula.split("~")[0].strip()
    for name, value in (("nn", nn), ("n_neighbors", n_neighbors)):
        if int(value) != value or value < 1:
            raise SpecificationError(f"{name} must be a whole number of at least 1.")
    if nn < 2:
        raise SpecificationError("nn must be at least 2 to estimate a variance.")
    if not caliper > 0:
        raise SpecificationError("caliper must be positive.")
    call = _capture_call(
        treatment=treatment, covariates=covariates, estimand=estimand,
        caliper=caliper, common_support=common_support, nn=nn, formula=formula,
        n_neighbors=n_neighbors,
    )

    data = prepare_data(data)
    for column in (treatment, outcome):
        if column is not None and column not in data.columns:
            raise missing_column_error(column, data.columns.tolist())
    if outcome is None:
        used = set(re.findall(r"\w+", formula)) if formula else {treatment}
        outcome = next((c for c in data.columns if c not in used), None)
        if outcome is None:
            raise SpecificationError("psm() needs outcome=.")
    if covariates is None and formula is None:
        covariates = [
            c for c in data.columns
            if c not in (treatment, outcome) and pd.api.types.is_numeric_dtype(data[c])
        ]
    X = _score_design(data, treatment, covariates, formula)
    if X.shape[1] == 0:
        raise SpecificationError("At least one covariate is required for the PS model.")

    complete = (X.notna().all(axis=1) & data[[treatment, outcome]].notna().all(axis=1)).to_numpy()
    if not complete.all():
        if not complete.any():
            raise DataError("Every row has a missing value.")
        columns = [c for c in [outcome, treatment] if data[c].isna().any()]
        columns += [c for c in X.columns if X[c].isna().any()]
        warnings.warn(
            rows_dropped_warning(int((~complete).sum()), len(data), columns),
            RowsDroppedWarning, stacklevel=2,
        )
        data, X = data.loc[complete], X.loc[complete]
    t = data[treatment].to_numpy(dtype=float)
    if set(np.unique(t)) != {0.0, 1.0}:
        raise SpecificationError(
            f"'{treatment}' must contain both 0 (control) and 1 (treated), and nothing else."
        )
    omitted = find_collinear(X.assign(_const=1.0)[["_const", *X.columns]])
    if omitted:
        warnings.warn(
            f"psm(): collinear covariates left out of the score model: {omitted}.",
            CollinearityWarning, stacklevel=2,
        )
        X = X.drop(columns=omitted)

    # The logit is fitted on standardised covariates, where Newton's method is
    # accurate also for squares and incomes, and mapped back.
    x = X.to_numpy()
    mean, sd = x.mean(axis=0), x.std(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # replaced by the overlap warning below
        fitted = _Logit(t, np.column_stack([np.ones(len(x)), (x - mean) / sd])).fit(
            disp=False, method="newton", maxiter=100, tol=1e-12)
    ps = np.asarray(fitted.predict())
    # For the ATT only scores near 1 matter: treated without comparable controls.
    hopeless = (1.0 - ps < 1e-5) | ((ps < 1e-5) & (wanted == "ate"))
    if hopeless.any():
        warnings.warn(
            f"psm(): {int(hopeless.sum())} observations have a score of almost 0 or 1, so "
            "no one comparable exists in the other group. Stata stops here. Drop a "
            "covariate that (nearly) determines the treatment, or trim the sample "
            "(common_support=True, caliper=).",
            NumericalWarning, stacklevel=2,
        )
    back = np.diag(np.concatenate([[1.0], 1.0 / sd]))
    back[0, 1:] = -mean / sd
    V_gamma = back @ np.asarray(fitted.cov_params()) @ back.T
    z = np.column_stack([np.ones(len(x)), x])

    if common_support:
        low = max(ps[t == 1].min(), ps[t == 0].min())
        high = min(ps[t == 1].max(), ps[t == 0].max())
        keep = (ps >= low) & (ps <= high)
        data, t, ps, z = data.loc[keep], t[keep], ps[keep], z[keep]
        if len(np.unique(t)) < 2:
            raise DataError("No common support: the scores of the two groups do not overlap.")

    y = data[outcome].to_numpy(dtype=float)
    est = _estimate(
        y=y, t=t.astype(int), ps=ps, z=z, V_gamma=V_gamma, att=wanted == "att",
        m=int(n_neighbors), h=int(nn), caliper=caliper,
    )
    tau, se = est["tau"], est["se"]
    stat = tau / se if se > 0 else float("nan")
    return PSMResult(
        effect=tau,
        se=se,
        z_stat=stat,
        p_value=float(2 * _norm.sf(abs(stat))),
        conf_int=(tau - 1.96 * se, tau + 1.96 * se),
        n_treated=int(t.sum()),
        n_control=int(len(t) - t.sum()),
        n_matched=est["n_matched"],
        caliper=caliper,
        estimand=wanted,
        call=call,
        original_data=data.copy(),
        treatment=treatment,
        weights=est["weights"],
        matched=est["weights"] > 0,
        outcome=outcome,
        max_matches=est["max_matches"],
        propensity_score=ps,
        match_sets=est["sets"],
    )
