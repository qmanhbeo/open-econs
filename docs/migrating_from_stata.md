# Migrating from Stata to open-econs

Every estimator returns the same kind of result (`summary()`, `tidy()`,
`vcov()`, `export()`), and its numbers are checked against Stata at 1e-6
where a Stata command exists. Standard errors are robust (HC1, Stata's
`vce(robust)`) by default; pass `vcov="iid"` for Stata's plain default.

## Side-by-side cheat sheet

| Stata | open-econs |
| --- | --- |
| `reg y x1 x2` | `oe.ols("y ~ x1 + x2", data=df, vcov="iid")` |
| `reg y x, robust` | `oe.ols("y ~ x", data=df)` (HC1 is the default) |
| `reg y x, vce(hc3)` | `oe.ols("y ~ x", data=df, vcov="HC3")` |
| `reg y x, cluster(firm)` | `oe.ols("y ~ x", data=df, cluster="firm")` |
| `newey y x, lag(2)` | `oe.ols("y ~ x", data=df, vcov="HAC", lags=2, time="year")` |
| `xtreg y x, fe` | `oe.fe("y ~ x", data=df, entity="firm", vcov="iid")` |
| `xtreg y x, fe vce(cluster firm)` | `oe.fe("y ~ x", data=df, entity="firm")` (the default) |
| `xtreg y x, re` | `oe.PanelContext(df, "firm", "year").re("y ~ x")` |
| `reghdfe y x, absorb(firm year) vce(cluster firm)` | `oe.fe("y ~ x", data=df, fixed_effects=["firm", "year"], cluster="firm")` |
| `ivregress 2sls y w (x = z)` | `oe.iv("y ~ 1 + w \| x ~ z", data=df)` |
| `ivreg2 ..., gmm2s` | `oe.gmm("y ~ 1 + w \| x ~ z1 + z2", data=df)` |
| `xtabond2` (difference GMM) | `oe.abond("y ~ x", data=df, entity="firm", time="year")` |
| `logit y x` / `probit y x` | `oe.logit("y ~ x", data=df, vcov="iid")` / `oe.probit(...)` |
| `margins, dydx(*)` | `oe.logit(...).margins()` |
| `mlogit`, `ologit`, `oprobit` | `oe.mlogit(...)`, `oe.ologit(...)`, `oe.oprobit(...)` |
| `tobit y x, ll(0)` | `oe.tobit("y ~ x", data=df, left=0, vcov="iid")` |
| `ppmlhdfe y x, absorb(firm year)` | `oe.poisson("y ~ x", data=df, fixed_effects=["firm", "year"])` |
| `nbreg y x` | `oe.nbreg("y ~ x", data=df, dispersion="const_stata")` |
| `qreg y x` | `oe.quantile_reg("y ~ x", data=df, tau=0.5)` |
| `reg y i.treat##i.post` | `oe.did("y ~ treat*post", data=df, treatment="treat", post="post")` |
| `csdid y, ivar(firm) time(year) gvar(first)` | `oe.did_cs(df, outcome="y", entity="firm", time="year", cohort="first")` |
| `rdrobust y x, c(0)` | `oe.rdd(df, outcome="y", running="x", cutoff=0.0)` |
| `teffects psmatch` / `psmatch2` | `oe.psm(df, treatment="treat", covariates=["x1", "x2"], outcome="y")` |
| `synth y ..., trunit() trperiod()` | `oe.synth(df, outcome="y", treated_unit="A", donor_pool=[...], entity="unit", time="year", pre_period=..., post_period=...)` |
| `oaxaca y x, by(group)` | `oe.oaxaca("y ~ x", data=df, by="group")` |
| `nl (y = {a}*exp(-{b}*x)+{c})` | `oe.nls("y ~ a*exp(-b*x)+c", data=df, start_values={"a": 1, "b": 1, "c": 0})` |
| `boottest x` | `oe.boottest(result, "x", data=df)` |
| `esttab m1 m2` | `oe.etable([m1, m2])`, then `.to_latex()` |

The reference checks behind these rows are in
[tests/stata/tests](../tests/stata/tests): each test file names the Stata command and
version it was checked against.

## Differences to know

- **Formulas** use R-style syntax (`y ~ x1 + x2`); factors are `C(name)` and
  interactions `a*b` or `a:b`.
- **Robust by default.** HC1 for cross-section and maximum-likelihood models,
  clustered on the entity for panel estimators. Stata's defaults are one
  `vcov="iid"` away.
- **Collinear regressors** are omitted with a warning and listed in
  `result.omitted`, as Stata's `(omitted)`.
- **Few clusters.** With fewer than 30 clusters open-econs warns and points
  to `oe.boottest`.
- **Results are read-only** and return named pandas objects. `result.export`
  writes JSON or CSV.

## Status notes

- `did_cs(..., vcov="HAC")` is a project convention with no Stata or R
  reference and warns with `ConventionWarning`. Use the default clustered
  standard errors for publication.
- `nls` needs the optional `[nls]` extra (`pip install "verimetrics[nls]"`).
- Nested logit (`nlogit`) is not implemented yet.
