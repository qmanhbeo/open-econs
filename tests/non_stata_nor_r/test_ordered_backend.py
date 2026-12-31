"""Backend tests for ``oe.ologit`` / ``oe.oprobit`` (tier 1).

These tests do NOT require Stata or R. They pin the public API contract:
input validation, intercept handling, predict class-probability algebra, and
margins. Coefficient / cutpoint / OIM and robust SE parity for both links lives
in ``tests/stata/tests/test_stata_ordered.py`` and
``tests/r/tests/test_r_ordered.py``.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from open_econs.models.limited.ordered import ologit


@pytest.fixture(scope="module")
def df_ordered() -> pd.DataFrame:
    rng = np.random.default_rng(1234)
    n = 600
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    eta = 0.7 * x1 - 0.5 * x2 + 0.3 * x3
    y_star = eta + rng.normal(0, 1, n)
    y = np.digitize(y_star, [-0.8, 0.2, 1.0]).astype(int)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3,
                         "y2": (y > 1).astype(int)})


@pytest.mark.parametrize("formula, kwargs", [
    ("y2 ~ x1 + x2 + x3", {}),
    ("y ~ nope", {}),
    ("y ~ x1 + x2 + x3", {"cov_type": "HC9"}),
], ids=["binary_depvar", "missing_column", "cov_type"])
def test_input_validation(df_ordered, formula, kwargs):
    with pytest.raises(ValueError):
        ologit(formula, data=df_ordered, **kwargs)


def test_result_api(df_ordered):
    # An intercept in the formula is silently dropped (OrderedModel supplies
    # the thresholds).
    r = ologit("y ~ 1 + x1 + x2 + x3", data=df_ordered)
    assert set(r.coefficients.index) == {"x1", "x2", "x3"}
    assert list(r.cutpoints.index) == ["cut1", "cut2", "cut3"]

    P = r.predict(type="probs")
    assert list(P.columns) == ["0", "1", "2", "3"]
    npt.assert_allclose(P.sum(axis=1).values, 1.0, rtol=0, atol=1e-12)
    npt.assert_array_equal(r.predict(type="class").values, P.values.argmax(axis=1))

    nd = df_ordered.iloc[:5].drop(columns=["y"])
    Pn = r.predict(newdata=nd, type="probs")
    assert Pn.shape == (5, 4)
    npt.assert_allclose(Pn.sum(axis=1).values, 1.0, rtol=0, atol=1e-12)

    mg = r.margins()
    for v in ["x1", "x2", "x3"]:
        npt.assert_allclose(mg.loc[mg["Variable"] == v, "dy/dx"].sum(), 0.0, atol=1e-9)
