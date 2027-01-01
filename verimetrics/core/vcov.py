"""One ``vcov=`` argument with one vocabulary for every estimator (2.0).

Every estimator that reports standard errors takes ``vcov=`` and resolves it
here, so the same spelling means the same thing everywhere and a typo fails
the same way everywhere.

Vocabulary (case-insensitive)
-----------------------------
``None`` (the default)
    The estimator's robust default, or ``"cluster"`` when ``cluster=`` is
    given.  Robust means HC1 for linear and maximum-likelihood models
    (Stata's ``vce(robust)``), and clustering on the entity for panel and
    DiD estimators that know the entity.
``"iid"``
    Classical (non-robust) standard errors.  Aliases: ``"nonrobust"``,
    ``"unadjusted"``, ``"homoskedastic"``, ``"oim"``.
``"HC0"``, ``"HC1"``, ``"HC2"``, ``"HC3"``
    White heteroskedasticity-robust variants, where the estimator has them.
    For maximum-likelihood models, HC0 is the plain sandwich and HC1 scales
    it by N/(N-1), which is what Stata's ``vce(robust)`` reports.
``"robust"``
    The estimator's robust default (HC1 for linear and ML models).  Aliases:
    ``"hetero"``, ``"heteroskedastic"``, ``"white"``.
``"cluster"``
    Cluster-robust; needs ``cluster=``.  Aliases: ``"clustered"``, ``"crv1"``.
``"HAC"``
    Newey-West; needs ``lags=`` where the estimator asks for it.  Aliases:
    ``"nw"``, ``"newey-west"``.

Results record the resolved value as ``result.vcov_type`` using the
canonical spellings above (``"iid"``, ``"HC1"``, ``"cluster"``, ``"HAC"``,
...), and a readable description as ``result.vcov_label``.
"""

from __future__ import annotations

from typing import Any, Iterable
from verimetrics.errors import SpecificationError

_ALIASES: dict[str, str] = {
    "iid": "iid",
    "nonrobust": "iid",
    "unadjusted": "iid",
    "homoskedastic": "iid",
    "oim": "iid",
    "hc0": "HC0",
    "hc1": "HC1",
    "hc2": "HC2",
    "hc3": "HC3",
    "cluster": "cluster",
    "clustered": "cluster",
    "crv1": "cluster",
    "hac": "HAC",
    "nw": "HAC",
    "newey-west": "HAC",
}
_ROBUST_ALIASES = frozenset({"robust", "hetero", "heteroskedastic", "white"})


def resolve_vcov(
    vcov: str | None,
    *,
    estimator: str,
    accepted: Iterable[str],
    robust: str | None = "HC1",
    default: str | None = None,
    cluster: Any = None,
    extra: dict[str, str] | None = None,
) -> str:
    """Resolve a user's ``vcov=`` to a canonical token this estimator supports.

    Parameters
    ----------
    vcov : str or None
        The user's value.  ``None`` selects ``"cluster"`` when *cluster* is
        given, else *robust*.
    estimator : str
        Name used in error messages, e.g. ``"ols()"``.
    accepted : iterable of str
        Canonical tokens the estimator supports.
    robust : str or None
        Canonical token that ``"robust"`` maps to; ``None`` when the
        estimator has no heteroskedasticity-robust option.
    default : str, optional
        Token used when *vcov* is ``None`` and no *cluster* is given;
        defaults to *robust*.
    cluster : optional
        The estimator's ``cluster=`` value, used to pick the default and to
        reject contradictory combinations.
    extra : dict, optional
        Estimator-specific lower-case spellings mapped to canonical tokens
        (for example ``{"kernel": "kernel"}``).

    Raises
    ------
    ValueError
        For an unknown or unsupported value, ``"cluster"`` without
        ``cluster=``, or ``cluster=`` combined with a non-cluster ``vcov``.
    """
    accepted_set = set(accepted)
    shown = ", ".join(repr(a) for a in sorted(accepted_set, key=str.lower))

    if vcov is None:
        if cluster is not None and "cluster" in accepted_set:
            token = "cluster"
        else:
            token = default if default is not None else (robust or "iid")
    else:
        if not isinstance(vcov, str):
            raise SpecificationError(
                f"{estimator}: vcov must be a string or None, got {vcov!r}. "
                f"Accepted values are: {shown}."
            )
        key = vcov.strip().lower()
        if extra and key in extra:
            token = extra[key]
        elif key in _ROBUST_ALIASES:
            if robust is None:
                raise SpecificationError(
                    f"{estimator}: vcov={vcov!r} is not available for this "
                    f"estimator. Accepted values are: {shown}."
                )
            token = robust
        elif key in _ALIASES:
            token = _ALIASES[key]
        else:
            raise SpecificationError(
                f"{estimator}: unknown vcov {vcov!r}. Accepted values are: {shown} "
                "(case-insensitive; 'robust' selects the estimator's robust default)."
            )

    if token not in accepted_set:
        raise SpecificationError(
            f"{estimator}: vcov={vcov!r} is not available for this estimator. "
            f"Accepted values are: {shown}."
        )
    if token == "cluster" and cluster is None:
        raise SpecificationError(f"{estimator}: vcov='cluster' needs cluster=<column>.")
    if cluster is not None and token not in ("cluster", "HAC"):
        raise SpecificationError(
            f"{estimator}: cluster= was given together with vcov={vcov!r}. "
            "Leave vcov unset (or pass vcov='cluster') for cluster-robust "
            "standard errors, or drop cluster=."
        )
    return token


def stamp_vcov(result: Any, token: str) -> Any:
    """Record the resolved token as ``result.vcov_type`` on a frozen result.

    Also rewrites the captured call so ``result.call`` shows ``vcov`` (the
    resolved token) instead of the internal ``cov_type`` spelling.
    """
    object.__setattr__(result, "vcov_type", token)
    # Only a per-instance dict: BaseModel.call is a shared class default.
    call = vars(result).get("call")
    if isinstance(call, dict):
        call.pop("cov_type", None)
        call["vcov"] = token
    return result


def statsmodels_mle_cov(
    token: str, nobs: int, groups: Any = None,
) -> tuple[str, dict[str, Any]]:
    """``(cov_type, cov_kwds)`` for a statsmodels ML fit, in Stata's conventions.

    statsmodels treats HC1 like HC0 for ML models and scales clustered
    covariances by ``G/(G-1) * (N-1)/(N-K)``.  Stata's ``vce(robust)`` is the
    sandwich times ``N/(N-1)`` and ``vce(cluster)`` is the cluster sandwich
    times ``G/(G-1)``; both are reproduced to ~1e-8 against the
    ``mlogit_basic`` Stata fixture.
    """
    if token == "iid":
        return "nonrobust", {}
    if token == "HC0":
        return "HC0", {}
    if token == "HC1":
        return "HC0", {"scaling_factor": nobs / (nobs - 1)}
    if token == "cluster":
        import numpy as np

        g = np.asarray(groups)
        n_groups = len(np.unique(g))
        return "cluster", {
            "groups": g,
            "use_correction": False,
            "scaling_factor": n_groups / (n_groups - 1),
        }
    raise SpecificationError(f"unsupported vcov token for an ML model: {token!r}")
