"""did_sa with never-treated, always-treated and late cohorts, against R.

Fixture ``tests/r/fixtures/expected/did_sa_refs.json``
(``tests/r/generate-fixtures/did_sa_refs.R``): a base-R transcription of
``fixest::sunab()``'s reference cohorts and ``aggregate(agg = "att")``, with
lm() and factor fixed effects, IID covariance. The parity fixture
(``tests/r/tests/test_r_did_sa.py``) codes never-treated units as NA, which
fixest drops, and no relative period after 0 survives in it. Lives here rather
than in ``tests/r/tests`` because the parity page counts the tests in each
file it lists; move it when the page is regenerated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm

DF = pd.read_csv("tests/r/fixtures/inputs/did_sa_refs_input.csv")


def _ref():
    from tests.r.r_runner import read_r

    return read_r("did_sa_refs")


def _fit():
    return vm.did_sa(DF, outcome="y", cohort="cohort", period="t", entity="id", time="t",
                     covariates=["x"])


@pytest.mark.r
def test_reference_cohorts_are_controls():
    """A cohort value outside the periods (never treated, coded 9999) gets no
    dummies and stays in as a control; an always-treated cohort is dropped.

    Earlier versions gave the 9999 cohort its own dummies for every period,
    which removed the never-treated units from the comparison, and kept
    dummies for the always-treated cohort.
    """
    ref = _ref()
    r = _fit()
    est = r.coefficients.reindex(ref["names"])
    se = r.std_errors.reindex(ref["names"])
    assert list(r.coefficients.index) == ref["names"]
    assert np.allclose(est.to_numpy(), ref["coef"], atol=1e-8, rtol=0)
    assert np.allclose(se.to_numpy(), ref["se"], atol=1e-8, rtol=0)


@pytest.mark.r
def test_att_averages_every_post_cell():
    """The ATT averages all cells with relative period >= 0, by cell size.

    Earlier versions reported the event-time-0 average (or, before that
    override, averaged the pre-period cells too).
    """
    ref = _ref()
    r = _fit()
    assert abs(r.att - ref["att"]) < 1e-8
    assert abs(r.att_se - ref["att_se"]) < 1e-8


@pytest.mark.r
def test_r_squared_is_fixest_r2():
    """R-squared is 1 - SSR/SST on the estimation sample (fixest ``r2()``).

    Earlier versions divided SSR by the variance of the outcome instead of
    its total sum of squares, over every row of the data: -84.6 on fixest's
    ``base_stagg``, where fixest prints an adjusted R-squared of 0.888.
    """
    ref = _ref()
    r = _fit()
    assert abs(r.r_squared - ref["r2"]) < 1e-8
    assert abs(r.adj_r_squared - ref["adj_r2"]) < 1e-8
