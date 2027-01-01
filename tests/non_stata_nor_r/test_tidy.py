"""Every coefficient or effect table uses the same seven tidy columns (2.0).

The per-estimator API tests already pin the columns for ols, iv, logit,
probit, gmm, robust_reg, nls, the panel estimators and the margins/irr
tables.  This file covers the remaining estimators in one place.
"""

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm
from verimetrics.core.tidy import TIDY_COLUMNS, stata_table


@pytest.fixture(scope="module")
def xs():
    rng = np.random.default_rng(0)
    n = 400
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    d = (x1 + rng.normal(size=n) > 0).astype(int)
    y = 1 + 0.5 * x1 - 0.3 * x2 + d + rng.normal(size=n)
    return pd.DataFrame({
        "y": y, "x1": x1, "x2": x2, "d": d,
        "ycens": np.clip(y, 0, None),
        "count": rng.poisson(np.exp(0.2 + 0.3 * x1)),
        "ord": np.digitize(y, [0.5, 1.5]),
        "cat": np.digitize(y, [0.5, 1.5]) + 1,
        "run": x1,
    })


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(1)
    units, periods = 40, 6
    rows = []
    for i in range(units):
        cohort = [0, 3, 4, 5][i % 4]
        a = rng.normal()
        for t in range(1, periods + 1):
            treated = int(cohort > 0 and t >= cohort)
            rows.append({
                "id": i, "t": t, "cohort": cohort, "treat": treated,
                "rel": (t - cohort) if cohort > 0 else -1,
                "y": a + 0.1 * t + 2.0 * treated + rng.normal(),
            })
    return pd.DataFrame(rows)


FITS = {
    "quantile_reg": lambda xs, p: vm.quantile_reg("y ~ x1 + x2", data=xs),
    "tobit": lambda xs, p: vm.tobit("ycens ~ x1 + x2", data=xs),
    "ologit": lambda xs, p: vm.ologit("ord ~ x1 + x2", data=xs),
    "poisson": lambda xs, p: vm.poisson("y_count ~ x", data=p.assign(
        y_count=np.random.default_rng(2).poisson(2, len(p)), x=p["t"] * 0.1 + p["y"] * 0.01),
        fixed_effects=["id"]),
    "nbreg": lambda xs, p: vm.nbreg("count ~ x1", data=xs),
    "rdd": lambda xs, p: vm.rdd(xs, outcome="y", running="run", cutoff=0.0),
    "psm": lambda xs, p: vm.psm(xs, treatment="d", covariates=["x1", "x2"], outcome="y"),
    "did_gardner": lambda xs, p: vm.did_gardner(
        p, outcome="y", first_stage="0 + C(id) + C(t)", second_stage="treat",
        treatment="treat", cluster="id"),
    "did_sa": lambda xs, p: vm.did_sa(p, outcome="y", cohort="cohort", period="t",
                                      entity="id", time="t"),
    "did_cs": lambda xs, p: vm.did_cs(p, outcome="y", entity="id", time="t", cohort="cohort"),
    "did_cs.aggte": lambda xs, p: vm.did_cs(
        p, outcome="y", entity="id", time="t", cohort="cohort").aggte(type="dynamic"),
    "arima": lambda xs, p: vm.arima(xs["y"], order=(1, 0, 0)),
}


@pytest.mark.parametrize("name", list(FITS))
def test_standard_columns(name, xs, panel):
    tbl = FITS[name](xs, panel).tidy()
    assert list(tbl.columns[:7]) == list(TIDY_COLUMNS), name
    assert len(tbl) > 0
    assert tbl["estimate"].notna().all()


def test_mlogit_outcome_column(xs):
    tbl = vm.mlogit("cat ~ x1 + x2", data=xs).tidy()
    assert list(tbl.columns) == ["outcome", *TIDY_COLUMNS]


def test_summary_keeps_stata_labels(xs):
    r = vm.ols("y ~ x1 + x2", data=xs)
    for label in ("Variable", "Coef", "Std Err", "P>|t|"):
        assert label in r.summary()
    z = stata_table(vm.logit("d ~ x1", data=xs).tidy(), "z")
    assert list(z.columns) == ["Variable", "Coef", "Std Err", "z", "P>|z|", "0.025", "0.975"]
