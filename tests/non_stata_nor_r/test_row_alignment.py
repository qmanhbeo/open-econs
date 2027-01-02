"""Every estimator must keep outcomes, regressors and clusters on the same rows.

Three situations used to go wrong, found while replicating Card and Krueger
(1994):

- repeated row labels, as ``pd.concat([before, after])`` makes: most estimators
  crashed;
- missing regressors with ``cluster=``: ``mlogit`` gave each row another row's
  cluster, and ``tobit`` crashed;
- missing cluster identifiers: some estimators crashed, others kept the rows.
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

pytestmark = pytest.mark.filterwarnings("ignore")

G = 60
MODELS = {  # formula, options
    "ols": ("y ~ x + z", {}),
    "fe": ("y ~ x + z", {"entity": "id"}),
    "iv": ("y ~ 1 | x ~ z + z2", {}),
    "gmm": ("y ~ 1 | x ~ z + z2", {}),
    "did": ("y ~ tr*post + x", {"treatment": "tr", "post": "post"}),
    "logit": ("b ~ x + z", {}),
    "probit": ("b ~ x + z", {}),
    "mlogit": ("o ~ x + z", {}),
    "ologit": ("o ~ x + z", {}),
    "tobit": ("yc ~ x + z", {}),
    "poisson": ("c ~ x + z", {"entity": "id"}),
    "nbreg": ("c ~ x + z", {}),
    "quantile_reg": ("y ~ x + z", {}),
    "robust_reg": ("y ~ x + z", {}),
}
CLUSTERED = ["ols", "fe", "iv", "gmm", "did", "mlogit", "tobit", "poisson", "nbreg"]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Two stacked periods (row labels repeat) with missing regressors."""
    rng = np.random.default_rng(0)
    waves = [pd.DataFrame({
        "id": np.arange(G), "post": p, "tr": (np.arange(G) < 30).astype(int),
        **{v: rng.normal(size=G) for v in ("x", "z", "z2", "u")},
    }) for p in (0, 1)]
    df = pd.concat(waves)
    df["x"] += df["z"] + 0.5 * df["z2"] + 0.4 * df["u"]
    df["y"] = df["x"] + df["tr"] * df["post"] + df["u"]
    df["b"] = (df["y"] > 0).astype(float)
    df["c"] = rng.poisson(np.exp(0.2 * df["x"].clip(-2, 2))).astype(float)
    df["o"] = pd.cut(df["y"], 3, labels=False).astype(float)
    df["yc"] = df["y"].clip(lower=0)
    df["cl"] = rng.integers(0, 14, len(df))
    df.iloc[[3, 70, 91], df.columns.get_loc("x")] = np.nan
    return df


def _fit(name: str, df: pd.DataFrame, **extra):
    formula, options = MODELS[name]
    return getattr(vm, name)(formula, df, **options, **extra)


def _same(a, b) -> None:
    for col in ("estimate", "std_error"):
        npt.assert_allclose(a.tidy()[col].astype(float), b.tidy()[col].astype(float), rtol=1e-7)


@pytest.mark.parametrize("name", MODELS)
def test_repeated_row_labels(panel, name):
    assert not panel.index.is_unique
    before = panel.copy()
    _same(_fit(name, panel), _fit(name, panel.reset_index(drop=True)))
    pd.testing.assert_frame_equal(panel, before)


@pytest.mark.parametrize("name", CLUSTERED)
def test_clusters_follow_their_rows_when_data_is_missing(panel, name):
    df = panel.reset_index(drop=True)
    _same(_fit(name, df, cluster="cl"), _fit(name, df.dropna(subset=["x"]), cluster="cl"))


@pytest.mark.parametrize("name", CLUSTERED)
def test_rows_without_a_cluster_are_dropped_as_in_stata(panel, name):
    df = panel.reset_index(drop=True).astype({"cl": float})
    df.loc[[8, 20, 55], "cl"] = np.nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = _fit(name, df, cluster="cl")
    assert any(issubclass(w.category, vm.RowsDroppedWarning) and "cl" in str(w.message)
               for w in caught)
    _same(r, _fit(name, df.dropna(subset=["cl"]), cluster="cl"))
    if name in ("ols", "iv", "did"):
        assert r.n_dropped == 6


@pytest.mark.parametrize("name", ["ols", "logit", "robust_reg", "nbreg", "quantile_reg"])
def test_fitted_values_keep_the_row_labels(panel, name):
    df = panel.reset_index(drop=True)
    df.index = df.index + 500
    fitted = _fit(name, df).fitted_values
    assert fitted.index.equals(df.index[df["x"].notna()])
