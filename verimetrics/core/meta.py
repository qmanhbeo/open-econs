"""Record result metadata shared by every estimator (2.0).

``omitted``
    Regressors dropped because they are collinear with earlier ones (or with
    the fixed effects), in the order they appear in the formula.
``n_dropped``
    Rows of the input data that the fit did not use (missing values,
    singletons or separated groups removed by the backend).  ``None`` when
    the estimator does not take a DataFrame of observations.
``convention``
    ``"stata"`` or ``"r"`` for estimators with a ``convention=`` switch,
    ``None`` for the rest.

Results are frozen after fit, so these helpers write with
``object.__setattr__``, the same way :func:`verimetrics.core.vcov.stamp_vcov`
records ``vcov_type``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from verimetrics._internal.formula import ROWS_DROPPED


def stamp_omitted(result: Any, omitted: Sequence[str]) -> Any:
    """Record the omitted (collinear) regressors on a frozen result."""
    object.__setattr__(result, "omitted", tuple(str(o) for o in omitted))
    return result


FEW_CLUSTERS = 30


def warn_few_clusters(result: Any, data: Any) -> None:
    """Warn when cluster-robust standard errors rest on few clusters.

    With fewer than about 30 clusters the cluster-robust variance is biased
    down and t-tests over-reject (Cameron and Miller 2015, "A Practitioner's
    Guide to Cluster-Robust Inference", J. Human Resources 50(2)).  Stata and
    R say nothing; verimetrics warns once per fit.
    """
    import warnings

    import pandas as pd

    from verimetrics.errors import FewClustersWarning

    if getattr(result, "vcov_type", "") != "cluster" or not isinstance(data, pd.DataFrame):
        return
    call = vars(result).get("call") or {}
    cl = call.get("cluster")
    cols = [cl] if isinstance(cl, str) else [c for c in (cl or []) if isinstance(c, str)]
    cols = [c for c in cols if c in data.columns]
    if not cols:
        return
    sample = data
    fitted = getattr(result, "fitted_values", None)
    idx = getattr(fitted, "index", None)
    if idx is not None and len(idx) and idx.isin(data.index).all():
        sample = data.loc[idx]
    for c in cols:
        g = int(sample[c].nunique(dropna=True))
        if g < FEW_CLUSTERS:
            warnings.warn(
                f"Only {g} clusters in '{c}'. Cluster-robust standard errors "
                f"are unreliable with fewer than about {FEW_CLUSTERS} clusters "
                "and tend to be too small (Cameron and Miller 2015). "
                "vm.boottest(result, '<coefficient>', data=...) gives a wild "
                "cluster bootstrap p-value that stays reliable.",
                FewClustersWarning,
                stacklevel=3,
            )


def stamp_sample(result: Any, data: Any) -> Any:
    """Record ``n_dropped`` and warn about few clusters, after a fit."""
    warn_few_clusters(result, data)
    nobs = getattr(result, "nobs", None)
    if nobs is None or not hasattr(data, "__len__"):
        return result
    try:
        before = int(getattr(data, "attrs", {}).get(ROWS_DROPPED, 0))
        n_dropped = before + int(len(data)) - int(nobs)
    except (TypeError, ValueError):
        return result
    object.__setattr__(result, "n_dropped", max(n_dropped, 0))
    return result
