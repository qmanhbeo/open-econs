"""One ``convention=`` switch for Stata-vs-R reference conventions (2.0).

Where Stata and R disagree on a finite-sample convention (a small-sample
factor, a covariance formula, an estimator's defaults), verimetrics
reproduces both and lets the user pick with ``convention="stata"`` (the
default everywhere) or ``convention="r"``.  The same spelling is used by
every estimator that has such a switch:

==============  ======================================  =============================
estimator       ``"stata"``                             ``"r"``
==============  ======================================  =============================
``iv``          ``ivregress`` SSR/N scale, no cluster   ``AER::ivreg`` / ``sandwich``
                small-sample correction                 SSR/(N-K), G/(G-1)
``poisson``     ``ppmlhdfe`` small-sample factors       ``fixest::fepois`` defaults
``nbreg``       ppmlhdfe-style factors                  ``fixest::fenegbin`` defaults
``quantile_reg`` ``qreg`` fitted Hall-Sheather VCE      ``quantreg`` Powell kernel VCE
``robust_reg``  ``rreg`` (bisquare M, rreg weights)     ``MASS::rlm`` (MM by default)
==============  ======================================  =============================

Results of these estimators record the choice as ``result.convention``.
"""

from __future__ import annotations

from typing import Any
from verimetrics.errors import SpecificationError

_ACCEPTED = ("stata", "r")


def resolve_convention(convention: str, *, estimator: str) -> str:
    """Return ``"stata"`` or ``"r"`` for a case-insensitive *convention*."""
    if isinstance(convention, str) and convention.strip().lower() in _ACCEPTED:
        return convention.strip().lower()
    raise SpecificationError(
        f"{estimator}: convention must be 'stata' or 'r', got {convention!r}."
    )


def stamp_convention(result: Any, convention: str) -> Any:
    """Record the convention on a frozen result and in ``result.call``."""
    object.__setattr__(result, "convention", convention)
    call = vars(result).get("call")
    if isinstance(call, dict):
        call["convention"] = convention
    return result
