"""Edge-case / adversarial tests for the v0.6 panel-data engine."""

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm


def _fe_x_vs_fe_z(df):
    pc = vm.PanelContext(df, entity="entity", time="time")
    # Coefficients are disjoint ('x' vs 'z') -> no common terms to compare.
    return pc.hausman(pc.fe("y ~ x"), pc.fe("y ~ z"))


@pytest.mark.parametrize("call", [
    lambda df: vm.fe("y ~ x + z", data=df),
    lambda df: vm.PanelContext(df).re("y ~ x + z"),
    lambda df: vm.PanelContext(df).fe("y ~ x + z"),
    _fe_x_vs_fe_z,
], ids=["fe_no_entity_time", "pc_re_no_entity_time", "pc_fe_no_entity_time",
        "hausman_no_common_terms"])
def test_invalid_panel_calls_raise(df_panel, call):
    with pytest.raises(ValueError):
        call(df_panel)


def test_duplicate_panel_index_raises(df_panel_dup_index):
    pc = vm.PanelContext(df_panel_dup_index, entity="entity", time="time")
    with pytest.raises(ValueError):
        pc.re("y ~ x + z")


@pytest.mark.parametrize("method", ["diff", "driscoll_kraay"])
def test_context_panel_methods_require_entity_time(df_panel, method):
    c = vm.PanelContext(df_panel)
    with pytest.raises(Exception):
        getattr(c, method)("y ~ x + z")


def test_fe_degenerate_panels(df_panel_single_entity):
    # Single entity
    r = vm.fe("y ~ x + z", data=df_panel_single_entity, entity="entity", vcov="HC1")
    assert np.isfinite(r.coefficients).all()
    assert r.nobs == len(df_panel_single_entity)

    # Single time period
    rng = np.random.default_rng(2)
    n = 40
    x = rng.normal(0, 1, n)
    df = pd.DataFrame({"y": 1.2 * x + rng.normal(0, 0.3, n), "x": x,
                       "entity": np.arange(n), "time": np.zeros(n, dtype=int)})
    r = vm.fe("y ~ x", data=df, time="time")
    assert np.isfinite(r.coefficients["x"])


def test_constant_outcome_does_not_crash(df_panel):
    df = df_panel.assign(y=5.0)
    r = vm.fe("y ~ x + z", data=df, entity="entity", time="time")
    assert np.isfinite(r.coefficients).all()
    assert np.isfinite(r.std_errors).all()


def test_hausman_singular_difference_is_safe():
    # No entity fixed effect -> FE and RE are numerically identical, so
    # V_fe - V_re is ~0; the test must return a finite statistic, not crash.
    np.random.seed(4)
    n_unit, n_time = 30, 5
    n = n_unit * n_time
    entity = np.repeat(np.arange(n_unit), n_time)
    time = np.tile(np.arange(n_time), n_unit)
    x = np.random.normal(0, 1, n)
    z = np.random.normal(0, 1, n)
    y = 1.5 * x - 0.7 * z + np.random.normal(0, 0.5, n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "entity": entity, "time": time})
    pc = vm.PanelContext(df, entity="entity", time="time")
    h = pc.hausman(pc.fe("y ~ x + z"), pc.re("y ~ x + z"))
    assert np.isfinite(h.statistic)
    assert 0.0 <= h.p_value <= 1.0
