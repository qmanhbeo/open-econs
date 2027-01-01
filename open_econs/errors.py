"""Typed errors and warnings raised by open-econs.

Every error subclasses both :class:`OpenEconsError` and the built-in it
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
regressors are dropped, and ``ConventionWarning`` (a ``UserWarning``) when
a result follows one software's convention where another's differs.
"""

from __future__ import annotations


class OpenEconsError(Exception):
    """Base class for every open-econs error."""


class SpecificationError(OpenEconsError, ValueError):
    """An argument, option combination or formula is invalid."""


class DataError(OpenEconsError, ValueError):
    """The data cannot support the requested model."""


class CollinearityError(OpenEconsError, RuntimeError):
    """Regressors are perfectly collinear."""


class ConvergenceError(OpenEconsError, RuntimeError):
    """An iterative estimator stopped before converging."""


class RowsDroppedWarning(RuntimeWarning):
    """Rows with missing values were dropped before fitting."""


class CollinearityWarning(UserWarning):
    """Collinear regressors were dropped before fitting."""


class ConventionWarning(UserWarning):
    """A result follows one software's convention where another's differs."""


__all__ = [
    "CollinearityError",
    "CollinearityWarning",
    "ConventionWarning",
    "ConvergenceError",
    "DataError",
    "OpenEconsError",
    "RowsDroppedWarning",
    "SpecificationError",
]
