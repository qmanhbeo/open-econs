"""PanelContext "kernel" / "HAC" alias tests.

Investigation (see hand-off): linearmodels' ``cov_type="kernel"`` maps to its
``DriscollKraay`` covariance estimator, which is a period-aggregation
(Arellano / Driscoll-Kraay) Bartlett-kernel Newey-West long-run variance -- the
same convention as :func:`open_econs.core.cov.newey_west_cov`. ``PanelContext``
therefore accepts ``"HAC"`` as an alias for ``"kernel"`` in :meth:`driscoll_kraay`
(``"kernel"`` retained for backward compatibility); they must produce identical
output, and both must agree with the project's own ``newey_west_cov``.
"""

import numpy as np
import pandas as pd
import pytest

import open_econs as oe
from open_econs.core.cov import _as_int_labels, newey_west_cov


@pytest.fixture(scope="module")
def df_hac() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n, t = 15, 10
    ids = np.repeat(np.arange(n), t)
    times = np.tile(np.arange(t), n)
    x = rng.standard_normal(n * t)
    z = rng.standard_normal(n * t)
    # Heteroskedastic-within-period errors so HAC actually matters.
    e = rng.standard_normal(n * t) * (0.3 + 0.5 * np.sin(times))
    y = 1.5 + 0.8 * x - 1.2 * z + e
    return pd.DataFrame({"y": y, "x": x, "z": z, "id": ids, "t": times})


@pytest.fixture(scope="module")
def ctx(df_hac):
    return oe.PanelContext(df_hac, entity="id", time="t")


def test_kernel_and_hac_aliases_and_lags(ctx):
    r_kernel = ctx.driscoll_kraay("y ~ x + z", cov_type="kernel")
    r_hac = ctx.driscoll_kraay("y ~ x + z", cov_type="HAC")
    # The two cov_type strings must be exact aliases (same estimator).
    assert np.allclose(r_kernel.vcov().values, r_hac.vcov().values, atol=1e-12)
    assert np.allclose(r_kernel.std_errors.values, r_hac.std_errors.values, atol=1e-12)
    assert np.allclose(r_kernel.coefficients.values, r_hac.coefficients.values, atol=1e-12)

    # Explicit lags=3 must equal passing bandwidth=3 to the "kernel" name ...
    r_hac3 = ctx.driscoll_kraay("y ~ x + z", cov_type="HAC", lags=3)
    r_kern3 = ctx.driscoll_kraay("y ~ x + z", cov_type="kernel", lags=3)
    assert np.allclose(r_hac3.vcov().values, r_kern3.vcov().values, atol=1e-12)
    # ... and differ from the default-bandwidth run (T=10 -> rule-of-thumb=2).
    assert not np.allclose(r_hac3.vcov().values, r_hac.vcov().values, atol=1e-10)


def test_invalid_cov_type_rejected(ctx):
    # cov_type="robust" (with its error message) is pinned in
    # test_cov_type_validation.py.
    with pytest.raises(ValueError):
        ctx.driscoll_kraay("y ~ x + z", cov_type="HC1")


def test_hac_matches_project_newey_west_cov(ctx, df_hac):
    # linearmodels Driscoll-Kraay (its default applies an N/(N-K) debiasing,
    # equivalent to newey_west_cov(adjust=True)) is the same period-aggregation
    # Bartlett-kernel Newey-West computation as the project's own cov routine.
    r = ctx.driscoll_kraay("y ~ x + z", cov_type="HAC", lags=2)
    X = np.column_stack([np.ones(df_hac.shape[0]), df_hac["x"].values, df_hac["z"].values])
    resid = df_hac["y"].values - X @ r.coefficients.values
    own = newey_west_cov(X, resid, max_lags=2, cluster=_as_int_labels(df_hac["t"].values),
                         adjust=True)
    assert np.allclose(r.vcov().values, own, atol=1e-6)
