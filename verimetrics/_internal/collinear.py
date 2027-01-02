"""Detect and drop perfectly collinear regressors, as Stata and R do.

Stata (``_rmcoll``), R (``lm``'s pivoted QR) and fixest all keep regressors
in the order they appear and drop a later one that is an exact linear
combination of those before it.  :func:`find_collinear` does the same with a
sequential Gram-Schmidt pass: column ``j`` is dropped when the part of it
orthogonal to the columns already kept is below ``tol`` of its own length
(R's ``lm`` uses the same relative test, with ``tol = 1e-7``).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from verimetrics.errors import CollinearityError, CollinearityWarning, SpecificationError

COLLINEAR_CHOICES = ("drop", "raise")


def triangular_factor(blocks: Sequence[np.ndarray], rows: int = 20_000) -> np.ndarray:
    """``R`` of the QR decomposition of the blocks side by side.

    Works through the rows in chunks, so it never copies the whole matrix, which
    with a few hundred instruments takes gigabytes.
    """
    n = blocks[0].shape[0]
    R = np.empty((0, sum(b.shape[1] for b in blocks)))
    for start in range(0, n, rows):
        chunk = np.column_stack([b[start:start + rows] for b in blocks])
        R = np.asarray(np.linalg.qr(np.vstack([R, chunk]), mode="r"))
    return R


def find_collinear(
    X: pd.DataFrame, tol: float = 1e-7, ref: pd.DataFrame | None = None,
) -> list[str]:
    """Names of the columns of ``X`` that are collinear with earlier columns.

    ``ref`` gives the columns before any fixed-effect demeaning; the test is
    then relative to their length, so a column the fixed effects absorb
    (demeaned to rounding noise) counts as collinear.
    """
    A = np.asarray(X.to_numpy(dtype=float), dtype=float)
    R = A if ref is None else np.asarray(ref.to_numpy(dtype=float), dtype=float)
    length = np.linalg.norm(R, axis=0)
    if A.shape[0] > A.shape[1]:
        # The triangular factor has the same inner products as the columns, so
        # the pass below gives the same answer on k rows instead of n.
        A = triangular_factor([A])
    n, k = A.shape
    basis = np.empty((n, k), order="F")
    kept = 0
    omitted: list[str] = []
    for j in range(k):
        v = A[:, j].copy()
        norm0 = float(length[j])
        if norm0 == 0.0 or float(np.linalg.norm(v)) <= tol * norm0:
            omitted.append(str(X.columns[j]))
            continue
        # Two projection passes ("twice is enough") keep the test stable.
        for _ in range(2):
            if kept:
                v -= basis[:, :kept] @ (basis[:, :kept].T @ v)
        norm1 = float(np.linalg.norm(v))
        if norm1 <= tol * norm0:
            omitted.append(str(X.columns[j]))
            continue
        basis[:, kept] = v / norm1
        kept += 1
    return omitted


def check_collinear_arg(collinear: str, estimator: str) -> str:
    if collinear not in COLLINEAR_CHOICES:
        raise SpecificationError(
            f"{estimator}: collinear must be 'drop' or 'raise', got {collinear!r}."
        )
    return collinear


def report_omitted(omitted: Sequence[str], *, collinear: str, estimator: str) -> None:
    """Raise or warn about regressors dropped for collinearity."""
    if not omitted:
        return
    names = ", ".join(omitted)
    if collinear == "raise":
        raise CollinearityError(
            f"{estimator}: regressors [{names}] are perfectly collinear with "
            "other regressors (or with the fixed effects). Drop them, or pass "
            "collinear='drop' to omit them the way Stata and R do."
        )
    noun = "regressor was omitted and gets" if len(omitted) == 1 else "regressors were omitted and get"
    warnings.warn(
        f"{estimator}: {len(omitted)} collinear {noun} no coefficient: "
        f"[{names}]. Stata and R omit the same ones; the list is "
        "in result.omitted. Pass collinear='raise' to stop instead.",
        CollinearityWarning,
        stacklevel=4,
    )


def report_omitted_instruments(omitted: Sequence[str], *, collinear: str, estimator: str) -> None:
    """Raise or warn about redundant instruments.

    Dropping one leaves the span of the instruments, hence every estimate, as it
    was.  Stata's ``ivregress`` notes it and R's ``ivreg`` does it silently.
    """
    if not omitted:
        return
    names = ", ".join(omitted[:8]) + (f" and {len(omitted) - 8} more" if len(omitted) > 8 else "")
    if collinear == "raise":
        raise CollinearityError(
            f"{estimator}: instruments [{names}] are perfectly collinear with the "
            "exogenous regressors or earlier instruments. Drop them, or pass "
            "collinear='drop'."
        )
    warnings.warn(
        f"{estimator}: {len(omitted)} redundant instrument(s) omitted, collinear with the "
        f"exogenous regressors or earlier instruments: [{names}]. The estimates do not "
        "depend on this.",
        CollinearityWarning,
        stacklevel=5,
    )


def drop_collinear(
    XX: pd.DataFrame, *, collinear: str, estimator: str,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Drop collinear columns from a design matrix (or raise)."""
    check_collinear_arg(collinear, estimator)
    omitted = find_collinear(XX)
    report_omitted(omitted, collinear=collinear, estimator=estimator)
    if omitted:
        XX = XX.drop(columns=omitted)
    return XX, tuple(omitted)


def within(X: pd.DataFrame, groups: Sequence[np.ndarray], iters: int = 100, tol: float = 1e-12) -> pd.DataFrame:
    """Demean the columns of ``X`` by one or more fixed-effect groupings.

    Alternating projections (the method fixest and reghdfe use), so that
    :func:`find_collinear` on the result finds regressors absorbed by, or
    collinear given, the fixed effects.
    """
    A = X.to_numpy(dtype=float).copy()
    codes = [pd.factorize(np.asarray(g))[0] for g in groups]
    for _ in range(iters):
        before = A.copy()
        for c in codes:
            counts = np.bincount(c)
            for j in range(A.shape[1]):
                means = np.bincount(c, weights=A[:, j]) / counts
                A[:, j] -= means[c]
        if float(np.max(np.abs(A - before))) <= tol * max(1.0, float(np.max(np.abs(before)))):
            break
    return pd.DataFrame(A, columns=X.columns, index=X.index)
