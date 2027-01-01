"""Typed errors and warnings, collinear regressors and result metadata (2.0)."""

import types
import warnings

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics._internal.errors import check_converged


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(3)
    n = 300
    x = rng.normal(size=n)
    d = pd.DataFrame({
        "id": np.repeat(np.arange(30), 10),
        "x": x,
        "x3": 3 * x + 1,  # collinear with Intercept and x
        "y": 1 + x + rng.normal(size=n),
        "b": (x + rng.normal(size=n) > 0).astype(int),
    })
    d["idv"] = d["id"] * 1.0  # collinear with the entity fixed effect
    return d


def test_errors_keep_their_builtin_base():
    assert issubclass(vm.SpecificationError, ValueError)
    assert issubclass(vm.DataError, ValueError)
    assert issubclass(vm.CollinearityError, RuntimeError)
    assert issubclass(vm.ConvergenceError, RuntimeError)
    assert issubclass(vm.RowsDroppedWarning, RuntimeWarning)
    for cls in (vm.SpecificationError, vm.DataError, vm.CollinearityError, vm.ConvergenceError):
        assert issubclass(cls, vm.VerimetricsError)
    assert issubclass(vm.VcovTypeNotSupportedError, vm.SpecificationError)


def test_typed_raise_sites(df):
    with pytest.raises(vm.DataError, match="not found"):
        vm.ols("y ~ nope", data=df)
    with pytest.raises(vm.SpecificationError, match="vcov"):
        vm.ols("y ~ x", data=df, vcov="HC9")
    with pytest.raises(vm.SpecificationError, match="collinear"):
        vm.ols("y ~ x", data=df, collinear="keep")


def test_rows_dropped_warning_and_n_dropped(df):
    d = df.copy()
    d.loc[:4, "x"] = np.nan
    with pytest.warns(vm.RowsDroppedWarning, match="Dropped 5 of 300"):
        r = vm.ols("y ~ x", data=d)
    assert r.n_dropped == 5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert vm.logit("b ~ x", data=df).n_dropped == 0


@pytest.mark.parametrize("fit", [
    lambda d, **k: vm.fe("y ~ x + idv", data=d, entity="id", **k),
    lambda d, **k: vm.logit("b ~ x + x3", data=d, **k),
    lambda d, **k: vm.probit("b ~ x + x3", data=d, **k),
], ids=["fe", "logit", "probit"])
def test_collinear_dropped_or_raised(df, fit):
    with pytest.warns(vm.CollinearityWarning):
        r = fit(df)
    assert len(r.omitted) == 1 and r.omitted[0] not in r.coefficients.index
    assert f"Omitted because of collinearity: {r.omitted[0]}" in r.summary()
    with pytest.raises(vm.CollinearityError):
        fit(df, collinear="raise")


def test_fe_collinear_matches_reduced_model(df):
    with pytest.warns(vm.CollinearityWarning):
        r = vm.fe("y ~ x + idv", data=df, entity="id")
    ref = vm.fe("y ~ x", data=df, entity="id")
    assert r.omitted == ("idv",)
    npt.assert_allclose(r.std_errors.values, ref.std_errors.values, rtol=0, atol=1e-12)


def test_non_convergence_raises():
    stub = types.SimpleNamespace(mle_retvals={"converged": False, "iterations": 35})
    with pytest.raises(vm.ConvergenceError, match="did not converge after 35"):
        check_converged(stub, "logit()")
    check_converged(types.SimpleNamespace(mle_retvals={"converged": True}), "logit()")


def test_convention_warning_category(df):
    d = df.assign(z=df["x"] + np.random.default_rng(0).normal(size=len(df)))
    import verimetrics.models.linear.iv as iv_mod
    iv_mod._WARNED.discard("iv_debiased_stata")
    with pytest.warns(vm.ConventionWarning, match="convention='r'"):
        vm.iv("y ~ 1 | x ~ z", data=d)


def test_few_clusters_warning(df):
    small = df[df["id"] < 12]
    with pytest.warns(vm.FewClustersWarning, match="Only 12 clusters in 'id'"):
        vm.ols("y ~ x", data=small, cluster="id")
    with warnings.catch_warnings():
        warnings.simplefilter("error", vm.FewClustersWarning)
        vm.ols("y ~ x", data=df, cluster="id")  # 30 clusters: no warning
        vm.ols("y ~ x", data=small)  # not clustered


def test_negative_variance_is_nan_not_zero():
    from verimetrics._internal.errors import se_from_vcov
    V = np.diag([4.0, -1.0, -1e-14])
    with pytest.warns(vm.NumericalWarning, match=r"\[b\]"):
        se = se_from_vcov(V, "ols()", names=["a", "b", "c"])
    assert se[0] == 2.0 and np.isnan(se[1]) and se[2] == 0.0
