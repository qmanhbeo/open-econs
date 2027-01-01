"""Stata parity tests for CEM autocuts (Pass 3a).

Validated per-observation (strata, weights, matched) against Stata 17's
``cem`` SSC package with ``autocuts(sturges|fd|scott|ss)`` on a 500-obs
synthetic fixture (``df_cem_autocuts.csv``).

All four methods run live through StataMP (the ``.dta`` files are regenerated
on each test run via ``tests/stata/generate-fixtures/cem_autocuts_{method}.do``).

Reference
---------
Stata source: https://github.com/IQSS/cem-stata (``cem-mata.do``)
Formula trace: ``cem-mata.do`` ``shsh()``, ``FD()``, ``scott()``,
``sturges()`` + ``rangen()``.
"""

from __future__ import annotations


import numpy.testing as npt
import pandas as pd
import pytest

from verimetrics.models.causal.cem import cem
from ..stata_runner import EXPECTED_DIR, INPUTS_DIR, run_do

pytestmark = pytest.mark.stata

FIXTURE = INPUTS_DIR / "df_cem_autocuts.csv"

AUTOCUTS_METHODS = ["sturges", "fd", "scott", "ss"]


@pytest.fixture(scope="module", autouse=True)
def _run_stata_do_files():
    """Regenerate all four autocuts .dta files before running tests."""
    for method in AUTOCUTS_METHODS:
        run_do(f"cem_autocuts_{method}")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIXTURE)


@pytest.mark.parametrize("method", AUTOCUTS_METHODS)
def test_cem_autocuts_parity(df, method):
    """Per-observation strata, weights and matched flags match Stata (one fit);
    ``n_matched_strata`` equals Stata's number of distinct matched strata."""
    r = cem(df, treatment="t", covariates=["x1", "x2", "x3"], autocuts=method)
    stata = pd.read_stata(EXPECTED_DIR / f"cem_autocuts_{method}.dta")
    npt.assert_array_equal(r.strata.values, stata["cem_strata"].values)
    npt.assert_allclose(r.weights.values, stata["cem_weights"].values, rtol=1e-12)
    npt.assert_array_equal(r.matched.values, stata["cem_matched"].values)
    assert r.n_matched_strata == int(
        stata.loc[stata["cem_matched"] == 1, "cem_strata"].nunique()
    )
