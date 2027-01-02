"""Full covariance of ologit / oprobit, cutpoints included, against R.

Fixture ``tests/r/fixtures/expected/ordered_vcov.json``
(``tests/r/generate-fixtures/ordered_vcov.R``): ``ordinal::clm`` fitted to
tight convergence. The R parity tests for the ordered models
(``tests/r/tests/test_r_ordered.py``) check coefficients, cutpoints and slope
standard errors only. This file lives here rather than in ``tests/r/tests``
because the parity page counts the tests in each file it lists; move it when
the page is regenerated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm

DF = pd.read_csv("tests/r/fixtures/inputs/ordered_vcov_input.csv")


def _ref():
    from tests.r.r_runner import read_r

    return read_r("ordered_vcov")


@pytest.mark.r
@pytest.mark.parametrize("link", ["logit", "probit"])
def test_iid_vcov_includes_cutpoints_on_their_own_scale(link):
    """vcov() rows for cut1..cutJ are the cutpoints' covariance.

    Earlier versions returned statsmodels' covariance of its internal
    threshold parameters (the first cutpoint, then the logs of the gaps)
    under the labels cut2, cut3, ... when vcov="iid".
    """
    ref = _ref()[link]
    fit = getattr(vm, "o" + link)("y ~ x1 + x2 + x3", data=DF, vcov="iid")
    est = np.r_[fit.coefficients.to_numpy(), fit.cutpoints.to_numpy()]
    assert np.allclose(est, ref["coef"], atol=1e-6)
    assert np.allclose(fit.vcov().to_numpy(), np.array(ref["vcov"]), atol=1e-6)


FLAT = pd.read_csv("tests/r/fixtures/inputs/ordered_flat_input.csv")


@pytest.mark.r
@pytest.mark.parametrize("link", ["logit", "probit"])
def test_fit_reaches_the_maximum_on_a_flat_likelihood(link):
    """Slopes and cutpoints at the maximum, with regressors in the tens.

    Fixture ``ordered_flat`` (``ordinal::clm``, gradTol 1e-12). Earlier
    versions stopped where L-BFGS-B with differenced gradients did: cutpoints
    up to 2e-5 away.
    """
    from tests.r.r_runner import read_r

    ref = read_r("ordered_flat")[link]
    fit = getattr(vm, "o" + link)("yo ~ age + inc + ed", data=FLAT, vcov="iid")
    est = np.r_[fit.coefficients.to_numpy(), fit.cutpoints.to_numpy()]
    se = np.sqrt(np.diag(fit.vcov().to_numpy()))
    assert np.allclose(est, ref["coef"], atol=1e-8, rtol=0)
    assert np.allclose(se, ref["se"], atol=1e-8, rtol=0)
    assert abs(fit.llf - ref["loglik"]) < 1e-8
