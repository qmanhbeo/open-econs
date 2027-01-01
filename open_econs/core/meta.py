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
``object.__setattr__``, the same way :func:`open_econs.core.vcov.stamp_vcov`
records ``vcov_type``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def stamp_omitted(result: Any, omitted: Sequence[str]) -> Any:
    """Record the omitted (collinear) regressors on a frozen result."""
    object.__setattr__(result, "omitted", tuple(str(o) for o in omitted))
    return result


def stamp_n_dropped(result: Any, data: Any) -> Any:
    """Record how many rows of ``data`` the fit did not use."""
    nobs = getattr(result, "nobs", None)
    if nobs is None or not hasattr(data, "__len__"):
        return result
    try:
        n_dropped = int(len(data)) - int(nobs)
    except (TypeError, ValueError):
        return result
    object.__setattr__(result, "n_dropped", max(n_dropped, 0))
    return result
