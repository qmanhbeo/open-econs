"""Backend tests for ``oe.tobit`` (hand-rolled censored-normal MLE).

These tests do NOT require Stata or R. They pin the public API contract of
OE's own Tobit implementation: input validation, right-censoring plumbing, the
latent/observed/probability prediction algebra, ``sigma`` in the full vcov,
and margins. Left-censored / uncensored coefficient, sigma, log-scale, n_left
and SE parity lives in ``tests/stata/tests/test_stata_tobit.py`` and
``tests/r/tests/test_r_tobit.py``.

Tier 1 of the three-tier parity layout (rule 7).
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from open_econs.models.limited.tobit import tobit


@pytest.fixture(scope="module")
def df_tobit() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 500
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    ystar = 0.5 + 0.8 * x1 - 0.5 * x2 + 0.3 * x3 + rng.normal(0, 1, n)
    y = np.maximum(0.0, ystar)            # left-censored at 0
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.mark.parametrize("formula, kwargs", [
    ("y ~ x1 + x2", {"cov_type": "HC9"}),
    ("y ~ nope", {}),
    ("y ~ x1 + x2", {"cluster": "nope"}),
], ids=["cov_type", "missing_column", "cluster_column"])
def test_input_validation(df_tobit, formula, kwargs):
    with pytest.raises(ValueError):
        tobit(formula, data=df_tobit, **kwargs)


def test_right_censoring(df_tobit):
    rng = np.random.default_rng(3)
    ystar = 0.5 + 0.8 * df_tobit["x1"] - 0.5 * df_tobit["x2"]
    yr = np.minimum(2.0, ystar + rng.normal(0, 1, len(df_tobit)))
    df = df_tobit.assign(yr=yr)
    r = tobit("yr ~ x1 + x2", data=df, left=None, right=2.0)
    assert r.n_right == int((yr >= 2.0).sum())
    assert r.right == 2.0


def test_prediction_algebra_and_margins(df_tobit):
    """E[y*] vs E[y|x] vs P(y>0) algebra, sigma in the full vcov, and margins
    on E[y|x] = beta * P(y > left)."""
    r = tobit("y ~ x1 + x2 + x3", data=df_tobit, left=0)
    b = r.coefficients

    def xb(d):
        return (b["Intercept"] + d["x1"].values * b["x1"]
                + d["x2"].values * b["x2"] + d["x3"].values * b["x3"])

    npt.assert_allclose(r.predict(type="ystar").values, xb(df_tobit), rtol=0, atol=1e-9)
    # E[y|x] must be >= left limit (0).
    assert (r.predict(type="y").values >= -1e-9).all()
    pr = r.predict(type="pr_gt0").values
    assert (pr >= 0.0).all() and (pr <= 1.0).all()

    new = df_tobit.iloc[:5].copy()
    assert len(r.predict(newdata=new, type="y")) == 5
    npt.assert_allclose(r.predict(newdata=new, type="ystar").values, xb(new),
                        rtol=0, atol=1e-9)

    V = r.vcov(full=True)
    assert "sigma" in V.index
    assert V.loc["sigma", "sigma"] >= 0.0

    m = r.margins()
    pr_mean = r.fitted_pr.mean()
    for name in b.index:
        npt.assert_allclose(m.loc[m["Variable"] == name, "dy/dx"].iloc[0],
                            b[name] * pr_mean, rtol=0, atol=1e-9)
