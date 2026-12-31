import numpy as np
import pandas as pd

import open_econs as oe


def test_context_delegates_and_repr(df_ols, df_oaxaca):
    ctx = oe.Context(df_ols)
    r = ctx.ols("income ~ education + age")
    direct = oe.ols("income ~ education + age", data=df_ols)
    assert np.allclose(r.coefficients.values, direct.coefficients.values)
    assert ctx.ols("income ~ education").nobs == r.nobs  # reusable context

    s = repr(ctx)
    assert "Context" in s
    assert str(df_ols.shape[0]) in s

    d = oe.Context(df_oaxaca).oaxaca("income ~ education + age + female", by="female")
    assert d.nobs == len(df_oaxaca)


def test_vif(df_ols):
    ctx = oe.Context(df_ols)
    v = ctx.vif("income ~ education + age")
    assert isinstance(v, pd.Series)
    assert v.name == "VIF"
    assert (v.values > 0.5).all()

    v_rhs = ctx.vif("education + age")
    assert v_rhs.index.name == "Variable"
    assert len(v_rhs) >= 2

    df = df_ols.copy()
    df["edu2"] = df["education"] * 2 + 0.01 * np.random.normal(0, 1, len(df))
    v_col = oe.Context(df).vif("income ~ education + edu2")
    assert v_col.max() > 5
