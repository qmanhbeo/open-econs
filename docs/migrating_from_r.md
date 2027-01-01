# Migrating from R to open-econs

open-econs covers much of what `fixest`, `estimatr`, `plm`, `did`,
`rdrobust`, `MatchIt` and `Synth` do, with one kind of result object
(`summary()`, `tidy()`, `vcov()`, `export()`). Numbers are checked against
the R packages at 1e-6. Where Stata and R use different small-sample
factors, the default follows Stata and `convention="r"` gives R's.

## Side-by-side cheat sheet

| R | open-econs |
| --- | --- |
| `lm(y ~ x1 + x2)` | `oe.ols("y ~ x1 + x2", data=df, vcov="iid")` |
| `estimatr::lm_robust(y ~ x)` (HC2) | `oe.ols("y ~ x", data=df, vcov="HC2")` |
| `estimatr::lm_robust(y ~ x, clusters = firm)` | `oe.ols("y ~ x", data=df, cluster="firm")` |
| `sandwich::NeweyWest(m, lag = 2)` | `oe.ols("y ~ x", data=df, vcov="HAC", lags=2, time="year")` |
| `fixest::feols(y ~ x \| firm + year, vcov = ~firm)` | `oe.fe("y ~ x", data=df, fixed_effects=["firm", "year"], cluster="firm")` |
| `plm(y ~ x, model = "within")` | `oe.fe("y ~ x", data=df, entity="firm", vcov="iid")` |
| `plm(y ~ x, model = "random")` | `oe.PanelContext(df, "firm", "year").re("y ~ x")` |
| `plm(y ~ x, model = "pooling")` | `oe.PanelContext(df, "firm", "year").pooled("y ~ x")` |
| `fixest::feols(y ~ w \| x ~ z)` / `AER::ivreg` | `oe.iv("y ~ 1 + w \| x ~ z", data=df, convention="r")` |
| `fixest::fepois(y ~ x \| firm + year)` | `oe.poisson("y ~ x", data=df, fixed_effects=["firm", "year"], convention="r")` |
| `MASS::glm.nb(y ~ x)` | `oe.nbreg("y ~ x", data=df)` |
| `glm(y ~ x, family = binomial)` | `oe.logit("y ~ x", data=df, vcov="iid")` |
| `MASS::polr(y ~ x)` | `oe.ologit("y ~ x", data=df, vcov="iid")` |
| `AER::tobit(y ~ x, left = 0)` | `oe.tobit("y ~ x", data=df, left=0, vcov="iid")` |
| `quantreg::rq(y ~ x, tau = 0.5)` | `oe.quantile_reg("y ~ x", data=df, tau=0.5, convention="r")` |
| `did::att_gt(yname, tname, idname, gname)` | `oe.did_cs(df, outcome="y", entity="firm", time="year", cohort="first")` |
| `fixest::feols(y ~ sunab(first, year))` | `oe.did_sa(df, outcome="y", cohort="first", period="year", entity="firm", time="year")` |
| `did2s::did2s(...)` | `oe.did_gardner(df, outcome="y", first_stage="0 + C(firm) + C(year)", second_stage="treat", treatment="treat")` |
| `rdrobust::rdrobust(y, x, c = 0)` | `oe.rdd(df, outcome="y", running="x", cutoff=0.0)` |
| `rddensity::rddensity(x, c = 0)` | `oe.density_test(df, running="x", cutoff=0.0)` |
| `MatchIt::matchit(treat ~ x1 + x2)` | `oe.psm(df, treatment="treat", covariates=["x1", "x2"])` |
| `Synth::synth(...)` | `oe.synth(df, outcome="y", treated_unit="A", donor_pool=[...], entity="unit", time="year", pre_period=..., post_period=...)` |
| `fwildclusterboot::boottest(m, param = "x", clustid = "g", B = 9999)` | `oe.boottest(result, "x", data=df, cluster="g")` |
| `fixest::etable(m1, m2)` / `modelsummary` | `oe.etable([m1, m2])` |

The reference checks behind these rows are in
[tests/r/tests](../tests/r/tests): each test file names the R function and
version it was checked against.

## Differences to know

- **Formulas** use `formulaic`, which reads R-style formulas. Factors are
  `C(name)`. Absorbed fixed effects go in `fixed_effects=` rather than after
  `|`; in `iv` and `gmm` the part after `|` is the first stage, as in
  `fixest`.
- **Robust by default.** HC1 for cross-section and maximum-likelihood
  models, clustered on the entity for panel estimators. `lm`'s default is
  `vcov="iid"`.
- **Collinear regressors** are dropped with a warning and listed in
  `result.omitted`, as `lm` reports `NA` and `fixest` drops them.
- **Results are read-only** and return named pandas objects;
  `tidy()` columns follow `broom` (`term`, `estimate`, `std_error`, ...).

## Status notes

- `did_cs(..., vcov="HAC")` is a project convention with no R or Stata
  reference and warns with `ConventionWarning`. Use the default clustered
  standard errors for publication.
- `nls` needs the optional `[nls]` extra (`pip install "verimetrics[nls]"`).
- Nested logit (`nlogit`) is not implemented yet.
