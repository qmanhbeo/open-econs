import numpy as np
import pandas as pd

import verimetrics as vm


def test_latex_html_run_on_all_result_types():
    rng = np.random.default_rng(3)
    n = 60
    T = 5
    ent = np.repeat(np.arange(n), T)
    t = np.tile(np.arange(T), n)
    x = rng.normal(size=n * T)
    y = 0.5 * x + rng.normal(size=n * T)
    mu = rng.normal(size=n)
    y_level = y + mu[ent]
    df = pd.DataFrame({"y": y_level, "x": x, "firm": ent, "year": t})

    z = x + rng.normal(size=n * T)
    df["z"] = z
    ols_r = vm.ols("y ~ x", data=df)
    iv_r = vm.iv("y ~ 1 | x ~ z", data=df)

    pc = vm.PanelContext(df, entity="firm", time="year")
    fe_r = pc.fe("y ~ x")
    re_r = pc.re("y ~ x")
    diff_r = pc.diff("y ~ x")

    df["b"] = (rng.uniform(size=n * T) > 0.5).astype(int)
    logit_r = vm.logit("b ~ x", data=df)
    probit_r = vm.probit("b ~ x", data=df)

    did_r = vm.did(
        "y ~ treat * post",
        data=df.assign(treat=(df["firm"] % 2).astype(int), post=(df["year"] > 2).astype(int)),
        treatment="treat",
        post="post",
    )
    bal_r = vm.balance(df, treatment="b")
    ox_r = vm.oaxaca("y ~ x + b", data=df, by="b")
    ab_r = vm.abond("y ~ x", data=df, entity="firm", time="year")

    latex = ols_r.to_latex(caption="OLS", label="tab:ols")
    assert "OLS" in latex and "tab:ols" in latex
    assert "OLS" in ols_r.to_html(caption="OLS")
    assert len(ols_r.to_dict()["results"]) == 2

    for r in [ols_r, iv_r, fe_r, re_r, diff_r, logit_r, probit_r, did_r, ox_r, ab_r]:
        latex = r.to_latex()
        html = r.to_html()
        assert isinstance(latex, str) and "\\begin{tabular}" in latex
        assert isinstance(html, str) and "<table" in html

    assert isinstance(bal_r, pd.DataFrame)
