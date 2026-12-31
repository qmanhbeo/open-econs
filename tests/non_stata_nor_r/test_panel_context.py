"""PanelContext API + delegation tests for the v0.6 panel-data engine.

Coefficient / SE parity for FE, RE, pooled, FD and Hausman lives in
``tests/stata/tests/test_stata_panel.py``; this file only checks that every
panel result type renders tidy/summary/export correctly, that the legacy
Context delegates to PanelContext, and the gmm() entity-cluster default.
"""

import numpy as np

import open_econs as oe


def test_panelcontext_result_api(df_panel, tmp_path):
    pc = oe.PanelContext(df_panel, entity="entity", time="time")
    assert "entity" in repr(pc) and "time" in repr(pc)

    fe = pc.fe("y ~ x + z")
    re = pc.re("y ~ x + z")
    pooled = pc.pooled("y ~ x + z")
    fd = pc.diff("y ~ x + z")
    dk = pc.driscoll_kraay("y ~ x + z")
    # Pooled OLS / DK / FE / RE / cross-section OLS keep all observations;
    # first-difference drops the first period of each entity.
    for r in (fe, re, pooled, dk, pc.ols("y ~ x + z")):
        assert r.nobs == len(df_panel)
    assert fd.nobs < len(df_panel)

    # Random effects
    t = re.tidy()
    assert list(t.columns) == ["Variable", "Coef", "Std Err", "z", "P>|z|", "0.025", "0.975"]
    assert "x" in t["Variable"].values
    assert isinstance(re.summary(), str)
    assert re.n_entities > 0 and re.n_time > 0
    assert re.sigma2_effects >= 0.0 and re.sigma2_eps >= 0.0
    assert re.vcov().shape == (3, 3)
    pred = re.predict(newdata=df_panel)
    assert len(pred) == len(df_panel) and np.all(np.isfinite(pred.values))
    for name in ("re.csv", "re.json"):
        re.export(str(tmp_path / name))
        assert (tmp_path / name).exists()
    assert "results" in re.to_dict()

    # Hausman
    h = pc.hausman(fe, re)
    assert list(h.tidy().columns) == ["term", "value"]
    assert isinstance(h.summary(), str)
    assert h.df == 2
    assert h.rejected_at(0.05) in (True, False)
    d = h.to_dict()
    assert "statistic" in d and "rejected_at_default_alpha" in d

    # First difference
    assert fd.method == "first-difference"
    assert isinstance(fd, oe.core.results.OLSResult)
    assert isinstance(fd.summary(), str)
    v = fd.vcov()
    assert v.shape == (2, 2) and np.all(np.isfinite(v.values))


def test_context_delegates_to_panelcontext(df_panel):
    c = oe.Context(df_panel)
    pc = oe.PanelContext(df_panel, entity="entity", time="time")
    assert c.pooled("y ~ x + z").nobs == len(df_panel)
    fe_pc = pc.fe("y ~ x + z")
    fe_ctx = c.fe("y ~ x + z", entity="entity", time="time")
    assert np.allclose(fe_ctx.coefficients.values, fe_pc.coefficients.values)
    h = c.hausman(fe_pc, pc.re("y ~ x + z"))
    assert h.statistic >= 0.0


def test_panelcontext_gmm_cluster_defaults(df_panel):
    pc = oe.PanelContext(df_panel, entity="entity", time="time")
    formula = "y ~ x | z"
    # ctx.gmm(formula) with no explicit cluster must be identical to calling the
    # top-level gmm() directly with cluster=<entity col> and cov_type="cluster".
    delegated = pc.gmm(formula)
    direct = oe.gmm(formula, data=df_panel, cluster="entity", cov_type="cluster")
    assert delegated.cov_type == "cluster"
    assert delegated.step == "two-step"
    assert np.allclose(delegated.coefficients.values, direct.coefficients.values)
    assert np.allclose(delegated.std_errors.values, direct.std_errors.values)
    assert np.allclose(delegated.hansen_j, direct.hansen_j)

    # explicit cluster= overrides the entity default (and cov_type still
    # defaults to "cluster").
    r_cluster = pc.gmm(formula, cluster="time")
    direct_cluster = oe.gmm(formula, data=df_panel, cluster="time", cov_type="cluster")
    assert r_cluster.cov_type == "cluster"
    assert np.allclose(r_cluster.std_errors.values, direct_cluster.std_errors.values)
    # explicit cov_type="robust" is honored and no entity cluster is injected.
    r_robust = pc.gmm(formula, cov_type="robust")
    direct_robust = oe.gmm(formula, data=df_panel, cov_type="robust")
    assert r_robust.cov_type == "robust"
    assert np.allclose(r_robust.std_errors.values, direct_robust.std_errors.values)
