"""``seed=`` handling shared by every estimator that draws random numbers."""

from __future__ import annotations

import numpy as np



def as_generator(seed: int | np.random.Generator | None) -> np.random.Generator:
    """A NumPy Generator from an int, an existing Generator, or None."""
    return np.random.default_rng(seed)


def legacy_int_seed(seed: int | np.random.Generator | None) -> int | None:
    """An int for code that still needs ``RandomState``.

    An int passes through unchanged, so a given integer seed reproduces the
    same draws as before 2.0; a Generator contributes one draw, so passing the
    same Generator state reproduces the result too.
    """
    if seed is None or isinstance(seed, (int, np.integer)):
        return None if seed is None else int(seed)
    if isinstance(seed, np.random.Generator):
        return int(seed.integers(0, 2**32 - 1))
    raise TypeError(
        f"seed must be an int, a numpy.random.Generator or None, got {type(seed).__name__}."
    )
