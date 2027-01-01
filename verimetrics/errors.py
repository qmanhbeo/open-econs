"""Typed errors and warnings raised by verimetrics.

Every error subclasses both :class:`VerimetricsError` and the built-in it
replaced, so ``except ValueError`` / ``except RuntimeError`` written for 1.x
still catches it.

========================  ==================  ================================
Class                     Also a              Raised when
========================  ==================  ================================
``SpecificationError``    ``ValueError``      an argument or formula is invalid
``DataError``             ``ValueError``      the data cannot support the model
                                              (missing column, too few rows,
                                              a non-binary treatment ...)
``CollinearityError``     ``RuntimeError``    regressors are perfectly
                                              collinear and ``collinear=
                                              "raise"`` was asked for, or the
                                              design is singular
``ConvergenceError``      ``RuntimeError``    an iterative fit did not converge
========================  ==================  ================================

Warnings: ``RowsDroppedWarning`` (a ``RuntimeWarning``) when rows with
missing values are dropped, ``CollinearityWarning`` when collinear
regressors are dropped, ``ConventionWarning`` (a ``UserWarning``) when
a result follows one software's convention where another's differs,
``NumericalWarning`` when a number is reported as NaN because it could not
be computed reliably, and ``FewClustersWarning`` when cluster-robust standard
errors rest on few clusters.
"""

from __future__ import annotations


class VerimetricsError(Exception):
    """Base class for every verimetrics error."""


class SpecificationError(VerimetricsError, ValueError):
    """An argument, option combination or formula is invalid."""


class DataError(VerimetricsError, ValueError):
    """The data cannot support the requested model."""


class CollinearityError(VerimetricsError, RuntimeError):
    """Regressors are perfectly collinear."""


class ConvergenceError(VerimetricsError, RuntimeError):
    """An iterative estimator stopped before converging."""


class RowsDroppedWarning(RuntimeWarning):
    """Rows with missing values were dropped before fitting."""


class CollinearityWarning(UserWarning):
    """Collinear regressors were dropped before fitting."""


class ConventionWarning(UserWarning):
    """A result follows one software's convention where another's differs."""


class NumericalWarning(RuntimeWarning):
    """A quantity could not be computed reliably (for example a negative
    variance), so it is reported as NaN rather than a misleading number."""


class FewClustersWarning(UserWarning):
    """Cluster-robust inference with few clusters can over-reject."""


__all__ = [
    "CollinearityError",
    "CollinearityWarning",
    "ConventionWarning",
    "ConvergenceError",
    "DataError",
    "FewClustersWarning",
    "NumericalWarning",
    "VerimetricsError",
    "RowsDroppedWarning",
    "SpecificationError",
]
