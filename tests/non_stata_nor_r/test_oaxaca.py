"""API / identity tests for ``vm.oaxaca``.

Aggregate component values for every two-fold reference (pooled, omega,
group1, group2) and both three-fold directions are pinned against Stata in
``tests/stata/tests/test_stata_oaxaca.py``. This file covers what parity does
not: the result API, per-variable detail, float-weight references and their
string aliases, bootstrap SEs, and input validation.
"""

import json

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

import verimetrics as vm

FORMULA = "income ~ education + age + female"


def test_two_fold_result_api(df_oaxaca, tmp_path):
    d = vm.oaxaca(FORMULA, data=df_oaxaca, by="female")
    assert d.type == "two-fold"
    for v in (d.explained, d.unexplained, d.total_gap):
        assert isinstance(v, float)
    assert d.nobs == len(df_oaxaca)
    assert d.data_shape == (len(df_oaxaca), 4)  # Intercept + education + age + female
    assert len(d.by_groups) == 2 and set(d.by_groups) <= {"0.0", "1.0"}

    tidy = d.tidy()
    assert list(tidy.columns) == ["term", "estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high"]
    assert list(tidy["term"]) == ["explained", "unexplained", "total_gap"]
    assert tidy["std_error"].isna().all()  # no reps= -> no SEs

    detail = d.variable_detail
    assert {"term", "explained", "unexplained"} <= set(detail.columns)
    assert set(detail["term"]) == {"Intercept", "education", "age"}
    detail_tidy = d.tidy(detail=True)
    assert "term" in detail_tidy.columns and len(detail_tidy) == len(detail)

    assert "Oaxaca-Blinder" in d.summary()
    path = tmp_path / "decomp.json"
    d.export(str(path))
    data = json.loads(path.read_text())
    assert "formula" in data and "results" in data

    with pytest.raises(AttributeError, match="immutable"):
        d.new_attr = 42


@pytest.mark.parametrize("reverse", [False, True], ids=["default", "reverse"])
def test_three_fold_identities(df_oaxaca, reverse):
    d = vm.oaxaca(FORMULA, data=df_oaxaca, by="female",
                  decomposition_type="three-fold", reverse=reverse)
    assert d.type == "three-fold"
    assert list(d.tidy()["term"]) == ["endowment", "coefficients", "interaction", "total_gap"]
    assert abs(d.explained + d.unexplained + d.interaction - d.total_gap) < 1e-12
    detail = d.variable_detail
    assert abs(detail["endowment"].sum() - d.explained) < 1e-12
    assert abs(detail["coefficients"].sum() - d.unexplained) < 1e-12
    assert abs(detail["interaction"].sum() - d.interaction) < 1e-12

    d2 = vm.oaxaca(FORMULA, data=df_oaxaca, by="female")
    assert abs(d.total_gap - d2.total_gap) < 1e-10
    if reverse:
        d_norm = vm.oaxaca(FORMULA, data=df_oaxaca, by="female",
                           decomposition_type="three-fold")
        d_g1 = vm.oaxaca(FORMULA, data=df_oaxaca, by="female", reference="group1")
        assert abs(d.interaction + d_norm.interaction) < 1e-12
        assert abs(d.explained - d_g1.explained) < 1e-12


@pytest.mark.parametrize("ref", ["pooled", "omega", "group1", "group2", 0.3, 0.5, 0.8])
def test_two_fold_reference_identities(df_oaxaca, ref):
    d = vm.oaxaca(FORMULA, data=df_oaxaca, by="female", reference=ref)
    assert abs(d.explained + d.unexplained - d.total_gap) < 1e-12
    assert abs(d.variable_detail["explained"].sum() - d.explained) < 1e-12
    assert abs(d.variable_detail["unexplained"].sum() - d.unexplained) < 1e-12


@pytest.mark.parametrize("alias, ref", [
    (None, "pooled"),   # pooled is the default
    ("group1", 1.0),
    ("group2", 0.0),
], ids=["default_is_pooled", "group1_is_1.0", "group2_is_0.0"])
def test_reference_aliases(df_oaxaca, alias, ref):
    kw = {} if alias is None else {"reference": alias}
    a = vm.oaxaca(FORMULA, data=df_oaxaca, by="female", **kw)
    b = vm.oaxaca(FORMULA, data=df_oaxaca, by="female", reference=ref)
    assert abs(a.explained - b.explained) < 1e-12
    assert abs(a.unexplained - b.unexplained) < 1e-12


def test_bootstrap_std(df_oaxaca):
    d1 = vm.oaxaca(FORMULA, data=df_oaxaca, by="female", std=True, reps=50, seed=99)
    d2 = vm.oaxaca(FORMULA, data=df_oaxaca, by="female", std=True, reps=50, seed=99)
    d3 = vm.oaxaca(FORMULA, data=df_oaxaca, by="female", std=True, reps=50, seed=7)
    assert isinstance(d1.std, pd.Series)
    assert len(d1.std) == 2  # unexplained, explained
    npt.assert_allclose(d1.std.values, d2.std.values, rtol=1e-10)
    # A seed gives the same draws on statsmodels 0.14 (global NumPy seed) and
    # 0.15 (explicit rng); these values come from 0.14.6 and must not move.
    npt.assert_allclose(d1.std[["Unexplained", "Explained"]].values,
                        [0.9763462417060145, 0.6223678260789991], rtol=1e-10)
    assert not (d1.std.values == d3.std.values).all()
    # statsmodels returns the two-fold SEs as [unexplained, explained];
    # tidy() must pair each SE with its own component (before 2.0 they were
    # swapped).
    t1 = d1.tidy().set_index("term")
    assert t1.loc["explained", "std_error"] == d1.std["Explained"]
    assert t1.loc["unexplained", "std_error"] == d1.std["Unexplained"]
    assert "Std Err" in d1.summary()

    d_three = vm.oaxaca(FORMULA, data=df_oaxaca, by="female",
                        decomposition_type="three-fold", std=True, reps=50, seed=42)
    assert len(d_three.std) == 3  # endowment, coefficients, interaction


def test_by_labels_and_swap(df_oaxaca):
    df = df_oaxaca.copy()
    df["female"] = np.random.default_rng(0).choice(["Male", "Female"], len(df))
    d = vm.oaxaca(FORMULA, data=df, by="female")
    assert set(d.by_groups) == {"Male", "Female"}

    d = vm.oaxaca(FORMULA, data=df_oaxaca, by="female", swap=True)
    assert d.total_gap >= 0


def _non_binary(df):
    return df.assign(three=np.random.default_rng(0).choice([1, 2, 3], size=len(df)))


@pytest.mark.parametrize("formula, kwargs, transform, match", [
    (FORMULA, {"by": "female", "decomposition_type": "invalid"}, None, "Unknown"),
    ("income ~ education + age + three", {"by": "three"}, _non_binary, "must be binary"),
    ("income ~ education + age", {"by": "nonexistent"}, None, "not found"),
    (FORMULA, {"by": "female", "reference": "bad_ref"}, None, "Unknown reference"),
], ids=["decomposition_type", "non_binary_by", "missing_by", "reference"])
def test_input_validation(df_oaxaca, formula, kwargs, transform, match):
    df = transform(df_oaxaca) if transform else df_oaxaca
    with pytest.raises(ValueError, match=match):
        vm.oaxaca(formula, data=df, **kwargs)


def test_group_column_need_not_be_in_formula(df_oaxaca):
    """Stata's ``oaxaca y x, by(g)`` form: leaving ``by`` out of the formula
    gives exactly the result of writing it at the end."""
    with_by = vm.oaxaca("income ~ education + age + female", data=df_oaxaca, by="female",
                        reps=20, seed=1).tidy()
    without = vm.oaxaca("income ~ education + age", data=df_oaxaca, by="female",
                        reps=20, seed=1).tidy()
    pd.testing.assert_frame_equal(with_by, without)
