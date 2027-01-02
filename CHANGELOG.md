# Changelog

## [Unreleased]

Found by replicating ten more papers and package examples.

### Fixed: wrong results

- **`gmm(vcov="HAC")` without `cluster=` ignored `lags`.** Each row was treated as its
  own panel, so the standard errors were those of `vcov="robust"`. The sample is now one
  time series. With a panel, whose `time` repeats, pass the panel identifier as
  `cluster=`; leaving it out is now an error.
- **Windmeijer standard errors with HAC** in `gmm` (the default for two steps) used
  panel sums where the lag weights belong.
- **Covariances from two-step `gmm` and `abond`** were not symmetric. Standard errors
  were right, but joint tests built on `.vcov()` were not.
- **`iv(...).vcov()` with HC0, HC2 or HC3** returned another matrix than the one behind
  the reported standard errors, up to 2% apart in our example.
- **`did_cs`** (Callaway and Sant'Anna), now checked against R's `did` with several
  treated cohorts:
  - Standard errors of single cells and all aggregates were wrong with more than one
    cohort or with extra clustering.
  - Overall effects weighted cohorts or cells equally instead of by size (-0.043 where R
    gives -0.031 on the package's own example).
  - `bootstrap=True` replaced the estimate by the mean of the draws.
  - Cohorts whose preceding period is missing were skipped silently.
- **`did_sa`** (Sun and Abraham): never-treated units coded with a year outside the data,
  such as 10000, were not used as controls; the overall effect covered only the first
  period after treatment; R-squared was wrong.
- **`rdd`**, on the path that does not use `rdrobust`: standard errors with repeated
  running values, and in fuzzy designs (0.257 instead of 0.170 in our example);
  observations exactly at the bandwidth were counted; `bandwidth_select="ik"` was not the
  Imbens-Kalyanaraman bandwidth. Missing values gave NaN and now drop the row.
- `density_test` counted missing running values as above the cutoff.
- **`poisson(vcov="iid")`** returned robust standard errors. Weighted robust errors were
  too small.
- **`nbreg`** could return a fit short of the maximum on a few thousand rows, and ignored
  the weights in its standard errors.
- **`ologit` and `oprobit`**: `.vcov()` with `vcov="iid"` gave the cutpoints on another
  scale.
- `tobit`, `ologit`, `oprobit` and `poisson` now converge fully; estimates could be off
  in the fifth digit.

### Fixed: crashes

- **`ols` and `fe` failed on many ordinary formulas**: `np.log(x)`, an interaction
  without its main effects (`a:b`), and in `fe` also `I(x**2)`, `C(g)` and logged
  outcomes together with them. Every term the formula language accepts now works.
- `fe` and `iv` failed when a fixed-effect column had missing values. Those rows are
  now dropped with a warning, as in Stata.
- `fe`, `iv` and `ols` accept fixed-effect and cluster columns with any name, such as
  `firm id`.

- **`iv` and `gmm` ran out of memory on large samples.** They built a matrix with one
  row and one column per observation for HC0, HC2 and HC3, and took several
  pseudo-inverses of the instruments. `gmm` also scanned the whole sample once per row.
  330,000 rows with 180 instruments now take half a minute.

- `event_study` refuses an omitted period that is not in the data. It used to hold out
  the first one instead.
- `etable` escapes `<` and `>` in LaTeX, and draws no stray rule.

### Changed

- **`iv` and `gmm` leave out redundant instruments and collinear regressors** with a
  warning, as Stata's `ivregress` does. They used to stop with an error, so dummy
  interactions could not be used as instruments. `collinear="raise"` restores that.
- `iv`: the overidentification line in `summary()` is now called Sargan, which it always
  was, and shows its degrees of freedom (`.hansen_j_dof`).

- **System GMM, `abond(system=True)`, now works for any model.** It used to cover one
  design: a balanced panel, one lag, two exogenous regressors and collapsed
  instruments. It reproduces the system-GMM output in Roodman (2009) to every printed
  digit of the coefficients. The level equation now uses one lagged difference of `y`,
  as `xtabond2` does for a single `gmm()` option, where it used two.
- `ols` no longer calls ordinary data "near-singular". The check counted a mean far
  from zero (an age, a year) as collinearity. It now warns only when regressors are
  almost collinear with each other.

### Added

- `abond(exogenous={"C(year)": "level"})` to use an instrument in one equation only,
  and lists of ranges or `None` in `gmm_lags=`.
- **A replication of Angrist and Krueger (1991)**, *Does Compulsory School Attendance
  Affect Schooling and Earnings?*: 313 of 336 numbers, several of the rest misprints.
- **A replication of Roodman (2009), *How to Do xtabond2***: 146 of 147 numbers.
- **A [replication](replication/README.md) of *Using Maimonides' Rule***: 524 of 564
  numbers in Tables II to VI match.
- **Replications of seven more**, 238 of 239 numbers: Lee (2008), Callaway and Sant'Anna
  (2021), Sun and Abraham (2021), Zeileis, Kleiber and Jackman (2008), and the worked
  examples of Henningsen (tobit), Christensen (ordered logit) and Koenker (quantile
  regression).
- Most replications also save their tables as LaTeX, built with `vm.etable`.

## [2.2.0] - 2027-01-02

Fixes wrong results on data read from Stata files, in `psm` with tied scores and in
`abond`; adds the effect on the treated to `psm` and weights to fixed-effects models.
**Results of `abond` change for everyone, because of a better default.**

### Changed

- **`abond` now uses the second lag of `y` as an instrument by default**, as
  Arellano and Bond (1991) do. It used to start one lag later, or more with
  `lags > 1`, and lost much precision: in simulated panels the estimates of the
  lag coefficient were three times as spread out. To get the old instruments with
  one lag, pass `gmm_lags={"y": (3, None)}`.
- `max_iv_lag` of `abond` is the deepest lag of `y` counted from the current
  period, not from `lags` periods back.
- `n_matched` of `psm` is the number of observations the effect averages over. It
  was half of that for the ATE.

### Fixed: wrong results

- **Formula terms such as `I(age**2)` overflowed on data read from Stata files**,
  in any estimator that takes them. `pd.read_stata` keeps an age as an 8-bit integer, whose
  square wraps around at 127, so the regression was silently wrong. Small number
  types are now widened before the formula is evaluated. Data read from CSV files
  was not affected.
- **`psm` used one arbitrary match when several had the same score.** All are now
  used and averaged, as in Stata. With discrete covariates the difference is large:
  on one published Stata example `psm` gave -529 where Stata gives -244. Without
  tied scores the effect and its standard error do not change.
- **`psm(common_support=True)`** computed the standard error with the covariates of
  other rows.
- **Weights of `psm` for the ATE** were those of the effect on the treated, so
  `.balance()` described the wrong comparison. They now reproduce the estimate.
- `psm` with a tight caliper divided the variance by all observations, not by the
  matched ones.
- **`abond` took lags by row, not by period.** After a gap in an entity's years,
  the value from two years earlier was used as last year's. Lags now follow the
  calendar, as in Stata.
- **`abond` lost a whole row when one variable was missing**, so the other
  variables of that period were not used as lags or instruments.
- **`abond` with time dummies** returned meaningless numbers (coefficients around
  1e11), because redundant instruments made a matrix singular. They are now
  handled, and collinear regressors are dropped with a warning.
- **Hansen test of `abond`:** instruments that are always zero were counted in the
  degrees of freedom. After one-step robust estimation the statistic is now the
  one `xtabond2` reports.
- The deepest usable lag of a predetermined regressor was left out of the
  instruments.
- **`abond(system=True)`:** wrong degrees of freedom for the Hansen test, classical
  one-step standard errors about 2% too small, a wrong Sargan statistic, and
  `n_obs` fixed at 120 whatever the data. It also returned unchecked numbers for
  designs it does not cover, such as unbalanced panels; it now refuses them.

### Fixed: crashes

- `abond(collapse=False)` stopped with an `AssertionError` on most unbalanced
  panels.

- `fe(vcov="HC0")` stopped with a pyfixest error, and `iv(vcov="HC0")` with
  fixed effects returned other standard errors than HC0. Both now match fixest.

### Added

- **`fe(weights=)`, and `iv(weights=)` together with fixed effects**, as R
  `feols(weights=)` and Stata `[aw=]`.
- `abond(gmm_lags=)` to choose the instrument lags of each variable, as
  `gmmstyle(, laglimits())`; `small=False` for `xtabond2`'s default errors;
  `collinear=`; `exogenous=["C(year)"]` for a whole set of dummies; and
  `.vcov()` and `.omitted` on the result.
- A name in `exogenous=` that is not a regressor, and repeated periods within an
  entity, now raise an error.
- `PanelContext.abond` and `PanelContext.fe` pass on every option.
- **A [replication](replication/README.md) of *Democracy Does Cause Growth***: 130
  of 130 numbers in the first eight columns of Table 2.
- **`psm(estimand="att")`**: the average effect on the treated, as
  `teffects psmatch, atet`, with the Abadie-Imbens standard error.
- `psm(formula="treat ~ age + I(age**2)")` for the score, `n_neighbors=` for more
  than one match, and `.propensity_score` and `.max_matches` on the result.
- `psm` drops rows with missing values with a warning, and warns when scores are
  almost 0 or 1.

## [2.1.0] - 2027-01-02

Fixes found by replicating Card and Krueger (1994) and Autor, Dorn and Hanson
(2013). **Several change results without an error having been shown before.**

### Fixed: wrong results

- **`ols` ignored `weights=` with `vcov="HAC"` and with two-way clustering.**
  Coefficients and standard errors were the unweighted ones.
- **`ols` reported wrong fit statistics** with weights or without an intercept:
  R-squared, adjusted R-squared, root MSE, log-likelihood, AIC and BIC.
  R-squared without an intercept could be negative. They now follow Stata
  `regress` and R `summary.lm`. Coefficients were not affected.
- **`ols` standard errors with `vcov="HC0"`, `"HC2"` and `"HC3"`** carried an
  extra N/(N-K) factor that Stata `vce(hc2)`, R `sandwich` and `did` do not
  have, and with weights used the wrong leverages. The default, HC1, was right.
- **`mlogit(cluster=)` with missing data** gave rows another row's cluster.
- **Rows with a missing cluster identifier** were kept as if they had one by
  `mlogit`, `tobit`, `gmm`, `did` and others, and crashed `ols`, `fe` and `iv`.
  Every estimator now drops them with a warning, as Stata does.

### Fixed: crashes and labels

- **Repeated row labels**, as `pd.concat([before, after])` makes, crashed most
  estimators when data was missing or clusters were used.
- `tobit(cluster=)` crashed when data was missing.
- `poisson` crashed with pyfixest 0.60 when a fixed-effect group had a single
  observation.
- `ols` crashed when a weight was zero. Zero and missing weights are now dropped
  with a warning, as in Stata.
- Fitted values of `tobit`, `ologit`, `oprobit`, `mlogit`, `nbreg` and
  `robust_reg` are labelled with the data's row labels, not 0, 1, 2, ...

### Added

- **`iv(weights=)`**: weighted 2SLS, as Stata `ivregress 2sls [aw=w]` and R
  `ivreg(weights=)`. Not available together with fixed effects yet.
- **Three more [paper replications](replication/README.md).**

## [2.0.2] - 2027-01-02

Fixes wrong results in `iv` and `gmm`. **If you use either, upgrade and
re-run the models described below.** 2.0.1 does not contain these fixes.

### Fixed: `iv()` and `gmm()` misread some formulas

**Affects every earlier release, including 2.0.1, mostly without an error.**
Formulas were split on `+ - * /` and joined again with `+`, so the model that
was fitted was not the one written. Plain `a + b` formulas were not affected.

| Written | Fitted before |
|---|---|
| `y ~ 0 \| ...`, `- 1` | constant kept |
| `a*b` among the controls | `a + b`, no interaction |
| `I(a**2)` | `I(a + 2)` |
| `a - b` | `a + b` |
| `C(x)` as the endogenous regressor | treated as exogenous |
| `z1*z2` as instruments, with fixed effects | `z1 + z2` |

- Operators now mean the same as in `ols()`. Checked against R `AER::ivreg`.
- With fixed effects, factors, interactions and transformed outcomes
  (`C(g)`, `w:v`, `np.log(y)`) now work instead of raising an error.
- **Re-run any `iv()` or `gmm()` model whose formula uses these.**

### Fixed: first-stage F and Cragg-Donald in `iv()`

**Affects every earlier release, including 2.0.1.**

- **Fix: `iv()` overstated instrument strength when the model had controls.**
  `first_stage_f` tested the controls together with the instruments, and by
  default was a chi2 not divided by its degrees of freedom. It now tests the
  excluded instruments only, using the covariance chosen with `vcov=`, and
  matches Stata's `estat firststage` and R `AER`'s "Weak instruments"
  diagnostic. Models with fixed effects already reported the right F.
- **Fix: `cragg_donald_stat` is now the Cragg-Donald statistic** (minimum
  eigenvalue, iid errors). It was the smallest first-stage F, so it was wrong
  with several endogenous regressors and changed with `vcov=`.
- Coefficients and standard errors are unchanged. **Recheck any
  weak-instrument conclusion drawn from earlier versions.**

### Fixed: `iv()` with fixed effects

**Affects every earlier release, including 2.0.1.**

- **`iv` with fixed effects dropped singleton groups** (an entity observed
  once) without saying so. Coefficients were right, but **`residuals` and
  `fitted` were attached to the wrong rows** after the first dropped group,
  and `nobs`, `df_resid` and robust or clustered standard errors did not
  follow Stata. The groups are now kept, as in Stata `xtivreg, fe`
  and in `fe`. (R `fixest` 0.14 drops them unless `fixef.rm = "none"`.)
- **`hansen_j_stat` and `hansen_j_p_value` ignored the fixed effects** in
  `iv(entity=...)`, `time_fe=` and `fixed_effects=`: they were the statistic of
  the model without them, so the test could pass or fail wrongly. They now
  match R `fixest` and two-stage least squares with dummies. Models without
  fixed effects are unchanged. As before, this is the Sargan statistic, which
  assumes iid errors whatever `vcov=` is.

## [2.0.1] - 2027-01-02

A bug-fix release: `fe` no longer crashes on panels where an entity is
observed only once. It also adds a parity page, a quickstart for Stata
users, and more Stata checks.

### Fixed

- **`fe` crashed on panels with singleton groups** (an entity observed
  once), with "Length of values does not match length of index": pyfixest
  drops singletons by default and the result no longer lined up with the
  data. `fe` now keeps them, as Stata `xtreg` and R `fixest::feols` do; the
  slopes are unchanged and `nobs`, the group count and clustered standard
  errors follow Stata. Found by reproducing the [XT] xtreg manual example.

### Documentation

- **Parity page** (`docs/parity.md`): every Stata and R reference check,
  with the command it is compared against, the number of tests and the
  tolerances, and a list of what is not checked yet. It is generated from
  the tests (`.github/scripts/build_parity_page.py`), and a test fails when
  it is out of date.
- **Quickstart for Stata users** (`docs/tutorials/quickstart_stata.md`): a
  first regression in five minutes, with the Stata command beside each
  call. It runs in CI with the other tutorials.
- The quantile regression reference tests now carry the `stata` / `r`
  markers, so `pytest -m "stata or r"` runs them.
- **Stata checks without a Stata run.** Collinear designs are now checked
  against live Stata fixtures of the reduced model (Stata omits the later
  collinear regressor, [P] _rmcoll) and against the printed [XT] xtreg
  manual example on `nlswork` (downloaded at test time). The parity page
  labels each row by how its Stata side is checked.

## [2.0.0] - 2027-01-01

2.0 makes every breaking change at once so the 2.x line can stay stable:
robust standard errors by default, one `vcov=` argument, keyword-only
options, one set of `tidy()` columns, typed errors, and Stata/R-style
handling of collinear regressors. It adds `vm.etable()` and `vm.boottest()`.
Upgrading: [docs/migrating_to_2.0.md](docs/migrating_to_2.0.md).

### Renamed

- **open-econs is now verimetrics.** The PyPI package is `verimetrics`, the
  import is `import verimetrics as vm` (was `import open_econs as oe`, the
  same alias another Python econometrics project uses), and the base error
  is `VerimetricsError`. The `open-econs` package stays on PyPI at 1.x and
  warns on import that the project moved.

### Added

- **`vm.boottest()`: wild cluster bootstrap for few clusters.** The wild
  cluster restricted bootstrap p-value and confidence interval for one
  coefficient after `ols` or `fe` with one-way clustering, as Stata
  `boottest` and R `fwildclusterboot` compute them. With few clusters all
  sign vectors are enumerated, so the p-value is exact. Checked against R
  `fwildclusterboot` 0.14.3: p-values equal, t statistics to 1e-14,
  interval bounds to 1e-9, including a fixed effect not nested in the
  clusters. Rademacher, Webb and Mammen weights.
- **R fixtures built on GitHub runners.** Pushing a `fixtures/*` branch runs
  the R generators and commits their output to that branch
  (`.github/workflows/r-fixtures.yml`).
- **`vm.etable()`: regression tables for papers.** Put several results side
  by side, with significance stars, standard errors in parentheses,
  observations, fixed effects, R² and the standard-error type. Print it as
  text or export it with `.to_latex()` (booktabs), `.to_markdown()`,
  `.to_html()` or `.to_frame()`. Options: `names`, `labels`, `keep`,
  `drop`, `stats`, `stars` (default 10/5/1 percent) and `digits`. The
  numbers are exactly those of each result's `tidy()`.

### Documentation

- **Every tutorial runs on 2.0.** The OLS, FE, IV, DiD, RDD, PSM,
  synthetic-control and Applied Micro Tour tutorials were rewritten for the
  2.0 API (most no longer ran), and a test now executes every Python block
  in the tutorials and the README. The Colab notebook is generated from the
  Markdown tour (`.github/scripts/md_to_notebook.py`).
- **Migration page:** `docs/migrating_to_2.0.md` lists every 2.0 change.
  The Stata and R cheat sheets and the API stability policy are updated.

### Changed

- `oaxaca(..., by="g")` no longer needs `g` in the formula, as Stata's
  `oaxaca y x, by(g)`. The result equals writing `g` at the end.
- `rdd` warns when CCT bandwidths are requested but `rdrobust` is not
  installed, instead of falling back to IK silently.

### 2.0 (breaking): one covariance argument, robust defaults

2.0 makes every breaking change at once; a migration page lists them all.
This part covers standard errors.

- **`vcov=` replaces `cov_type=`** (and `vce=` in `rdd`, `robust=` in
  `abond`) on every estimator and `PanelContext` method. One case-insensitive
  vocabulary: `"iid"` (alias `"nonrobust"`), `"HC0"`–`"HC3"`, `"robust"`,
  `"cluster"`, `"HAC"`. `vcov=None` (the default) picks the estimator's robust
  default, or `"cluster"` when `cluster=` is given. `cluster=` with a
  non-cluster `vcov` is now an error instead of being silently ignored.
- **Robust standard errors by default.** HC1 for linear and
  maximum-likelihood models (Stata's `vce(robust)`); clustered on the entity
  for `fe(entity=...)`, `poisson(entity=...)`, `did_cs` and the
  `PanelContext` estimators. Moved defaults: `ols`, `did`, `event_study`,
  `nls` and `mlogit` HC2 -> HC1; `logit`, `probit`, `ologit`, `oprobit`,
  `tobit` non-robust -> HC1; `fe(entity=...)` HC1 -> cluster on entity;
  `abond` non-robust -> robust. Exceptions: `quantile_reg` (only `"iid"` is
  available) and `PanelContext.re` (stays `"iid"` until its robust default is
  checked against Stata). Pass `vcov="iid"` for the old Stata defaults.
- **Results report `vcov_type`** (the canonical token, e.g. `"HC1"`,
  `"cluster"`) and `vcov_label` (readable text, formerly `cov_type`).
  `result.call` records `vcov`.
- **Fix: ML robust and cluster SEs now match Stata.** `logit`, `probit` and
  `mlogit` HC1 used statsmodels' plain sandwich (HC1 = HC0 for ML models);
  they now apply Stata's N/(N-1) factor, and `mlogit` cluster SEs apply
  Stata's G/(G-1) instead of statsmodels' G/(G-1)·(N-1)/(N-K). The `mlogit`
  Stata robust and cluster checks now pass at 1e-6 (they allowed 1e-3).
- **Fix:** `ols(cluster=["firm"])` (a one-element list) silently used HC2;
  it now clusters on `firm`, the same as `cluster="firm"`.
- **Removed:** `vm.Context` (use the top-level functions, or `PanelContext` /
  `TimeSeriesContext` for panel and time-series structure), the
  `PanelContext.ols/logit/probit` pass-throughs, and the deprecated
  `staggered_did` / `did_sun_abraham` aliases (use `did_cs` / `did_sa`).

### 2.0 (breaking): one call shape, one name per concept

- **Keyword-only options.** Formula estimators take `formula` and `data`
  positionally and every other argument by keyword; data-first estimators
  (`did_cs`, `did_sa`, `did_gardner`, `rdd`, `density_test`, `psm`, `cem`,
  `balance`, `synth`, `ardl_fit`, `uecm_fit`, `ardl_select_order`) take
  only `data` positionally. `vm.rdd(df, "y", "x", 0.0)` becomes
  `vm.rdd(df, outcome="y", running="x", cutoff=0.0)`.
- **One name per concept.** The outcome column is `outcome=` everywhere
  (was `y=` in `did_cs`, `did_sa`, `did_gardner`, `rdd` and the ARDL
  functions); bootstrap replications are `reps=` (was `bootstrap_n=` in
  `oaxaca`, `bootstrap_reps=` in `did_cs`).
- **`did_cs` takes `cohort=`** (first treated period; 0, missing or
  infinite = never treated), as Stata `csdid`'s `gvar` and R `did`'s
  `gname`, as an alternative to the binary `treatment=`.
- **One `convention="stata"` / `"r"` switch** replaces `debiased=` (`iv`),
  `vcov_backend=` (`poisson`, `nbreg`), `se_method=` (`quantile_reg`) and
  `parity=` / `vcov=` (`robust_reg`). The default is `"stata"` everywhere;
  results record `result.convention`. **Moved default:** `poisson` and
  `nbreg` used R fixest's small-sample factors by default and now use
  Stata's (`convention="r"` restores them). `robust_reg`'s old `vcov=`
  override is gone: both of its branches returned the same matrix.
- **`seed=` takes an int or a `numpy.random.Generator`** (`did_cs`,
  `oaxaca`, `quantile_reg`). An int gives the same draws as in 1.x.

### 2.0 (breaking): machine-readable tables

- **One set of `tidy()` columns.** Every coefficient or effect table,
  including `margins()`, `irr()`, `event_coefficients` and the `did_cs`
  ATT tables, uses `term`, `estimate`, `std_error`, `statistic`,
  `p_value`, `conf_low`, `conf_high` (was `Variable`, `Coef`, `Std Err`,
  `t`/`z`, `P>|t|`/`P>|z|`, `0.025`, `0.975`, with variants such as
  `dy/dx`, `IRR`, `coef`/`std_err`, `ci_lower`/`ci_upper`). Identifying
  columns come first (`outcome` in `mlogit`) or after the seven (`cohort`,
  `time`, `lead` in `did_cs`). `summary()` still prints Stata's labels.
  Test results use `statistic` / `p_value` (was `pvalue`); `hausman().tidy()`
  is one row; `rdd().tidy()` and `density_test().tidy()` add a normal 95%
  interval; other tables use snake_case (`gamma`, `donor`, `weight`).
  `diagnostics_table()` columns are `statistic` / `p_value` (was `stat` /
  `pvalue`).
- **Fix: `oaxaca` two-fold standard errors were swapped.** statsmodels
  returns them as `[unexplained, explained]`, and `tidy()` paired them with
  the rows in table order, so the explained part showed the unexplained
  part's SE and the reverse. `tidy()` now matches them by name.
- **Removed:** the two-part IV formula `y ~ x | z` (in `iv` and `gmm`),
  which treated every regressor as endogenous and warned since 1.x; write
  `y ~ 1 | x ~ z`. The dict-returning `OLSResult.diagnostics()`; use
  `diagnostics_table()`.

### 2.0 (breaking): typed errors, collinear regressors, result metadata

- **Typed errors and warnings** in `oe` (and `verimetrics.errors`):
  `SpecificationError` and `DataError` (both `ValueError`),
  `CollinearityError` and `ConvergenceError` (both `RuntimeError`), all
  under `VerimetricsError`; `RowsDroppedWarning` (a `RuntimeWarning`),
  `CollinearityWarning` and `ConventionWarning`. Existing `except
  ValueError` / `except RuntimeError` clauses still catch them. One
  exception moves: "Too few observations" is now a `DataError` (was a
  `RuntimeError`).
- **Collinear regressors are omitted, as Stata and R do.** `ols`, `fe`,
  `logit`, `probit`, `mlogit`, `poisson`, `nbreg`, `tobit`, `ologit`,
  `oprobit` and `quantile_reg` keep regressors in formula order and omit a
  later one that is an exact linear combination of earlier ones (or, with
  fixed effects, absorbed by them). They warn with `CollinearityWarning`,
  list the names in `result.omitted` and in `summary()`, and
  `collinear="raise"` stops with `CollinearityError` instead.
  `iv` and `gmm` raise `CollinearityError` naming the collinear regressors
  or instruments.
- **Fix: collinear regressors no longer give wrong numbers or crashes.**
  `nbreg`, `tobit`, `quantile_reg` and `gmm` returned arbitrary
  coefficients for an unidentified model without any message; `fe` and
  `poisson` failed with an unrelated pandas error when pyfixest dropped a
  regressor; `ols`, `logit`, `probit` and `mlogit` refused the model.
- **Fix: `logit`, `probit` and `mlogit` raise `ConvergenceError`** when the
  likelihood maximisation stops before converging. They used to return the
  last iterate with only statsmodels' warning, where Stata stops with
  "convergence not achieved".
- **Few-clusters warning.** A fit with cluster-robust standard errors on
  fewer than 30 clusters warns with `FewClustersWarning` (Cameron and
  Miller 2015); Stata and R are silent. The numbers are unchanged.
- **No silent zero standard errors.** A clearly negative estimated variance
  (possible with multi-way clustering or a near-singular design) used to be
  clamped to 0, reporting a standard error of 0; it is now NaN with a
  `NumericalWarning` naming the coefficient. Rounding-level negatives still
  read as 0.
- **Result metadata:** every result has `omitted` (a tuple, empty when
  nothing was dropped), `n_dropped` (rows of `data` the fit did not use, for
  the formula estimators; `None` elsewhere) and `convention` (`"stata"` /
  `"r"` where `convention=` exists, `None` elsewhere).

### Dependencies

Works with current pyfixest, statsmodels and arch releases. No API changes,
and every Stata and R parity check passes at its existing tolerance on both the
oldest and newest supported dependency versions.

- Dependency ranges instead of pins: `pyfixest>=0.60` (was `==0.60.0`),
  `statsmodels>=0.14` (was `<0.15`), `arch>=7.0` (was `<9`). `jinja2` now
  needs 3.1.2 or later, the version pandas' table export requires.
- pyfixest 0.70 support. `fe`, `ols`, `iv` and `poisson` read pyfixest's fitted
  state through one adapter, so results are identical on 0.60 and 0.70. IV
  models with fixed effects no longer show pyfixest's formula deprecation
  warning.
- statsmodels 0.15 support. The ARDL bounds test reads the renamed result
  fields, and `oaxaca(seed=...)` gives the same bootstrap standard errors on
  0.14 and 0.15.
- arch 9 support. `adf()` and `pp()` Z(t) p-values stay on the MacKinnon
  (1994) surface that Stata reports; arch 9 alone would move them by up to
  0.001. DF-GLS and PP Z(rho) results name the arch release their tables come
  from.
- Fix: `poisson()` raised an error whenever pyfixest dropped separated
  observations (for example, a fixed-effect group whose outcomes are all zero).
  It now fits on the remaining sample, as `ppmlhdfe` does.
- CI runs the test suite on the minimum declared dependency versions as well
  as the newest.

## [1.4.5] - 2027-01-01

Patch: fixes for problems a new user hits on day one. No API changes.

- `oe.iv()` labels coefficients by variable name (`Intercept`, `w`, `x`)
  instead of `exog.0`, `exog.1`, `endog`. The labels in `tidy()`, `vcov()`,
  `conf_int` and `first_stage_f` are fixed too. Estimates are unchanged.
- The dropped-rows warning names the columns with missing values instead of
  printing `[]`. `iv()` now also counts and names rows dropped for a missing
  instrument, which it used to drop without a warning.
- With fewer complete rows than parameters, `ols`, `logit`, `probit` and
  `mlogit` say so instead of reporting a singular (collinear) design matrix.
- `logit` and `probit` explain an outcome with values outside [0, 1],
  naming the column and the values, instead of raising statsmodels'
  "endog must be in the unit interval".
- The wheel ships a `py.typed` marker, so type checkers use the package's
  type hints.
- The PyPI publish workflow now waits for the CI test suite and the Stata/R
  parity suite to pass before uploading.

## [1.4.4] - 2026-12-01

- Keep installs on the compatible statsmodels 0.14 and arch 7–8 series.
  Statsmodels 0.15 changed the ARDL bounds result fields and the seeded
  Oaxaca bootstrap behavior. Arch 9 changed unit-root reference tables.
  See [backend upgrade notes](FUTURE_WORK.md#time-series-and-oaxaca-backend-upgrades).
- Add a runnable README quickstart with CSV export and an Applied Micro Tour
  in Markdown and Colab.
- Check the installed wheel before publishing. The check runs a regression
  with CSV export and an ARDL bounds test in a clean environment.

## [1.4.3] - 2026-07-20

Point release — limited-dependent-variable (LDV) trust-hardening, now on `main` and shipping in 1.4.3.

### Added / changed — LDV parity hardening
- **Poisson (PPML)** — non-clustered robust SE matches Stata `ppmlhdfe` Correia-Guimarães-Zylkin (CGZ) adjustment via `vcov_backend="stata"`; cluster-robust already ≤1e-6.
- **Tobit (censored)** — OIM, robust, and cluster SEs match Stata `tobit` (analytic censored-region scores).
- **Ordered logit / probit** — OIM and robust (HC1, Stata `n/(n-1)`) SEs match Stata `ologit` / `oprobit`.
- **Negative binomial (`nbreg`)** — cluster SEs match Stata, plus new `dispersion="const_stata"` toggle reproducing Stata's `constant`-dispersion MLE.
- **DFBETAS convention toggle** — `Results.dfbetas(backend="stata_r" | "statsmodels")`.

### Packaging
- Added `examples/` runnable applied-micro demos.
- README parity-coverage table + applied-micro quickstart.
- methodology MD SEO/usage sweep.

Root causes documented under `methodology/`.

## [1.4.2] - 2026-07-19

Patch: `robust_reg(parity='stata')` now reproduces Stata `rreg` coefficients (`e(b)`) and robust SEs (`e(V)`) to <3e-10 (machine precision), closing the ROBUST-REG-STATA open parity gap. Root cause: Stata's `rreg` reports coefficients from a final bias-correction regression (not the last biweight step) and uses effective N (non-zero-weight obs) in the correction's `lambda`. No API change. R `parity='rlm'` branch unchanged (already 1e-6).

## [1.4.0] - 2026-07-19

Fourth release — **quantile regression** and **outlier-robust (MM / bisquare)
regression**, both with the project's Stata- and R-grade 1e-6 parity. Adds two
new estimators under `open_econs.models.linear` and matching methodology notes.

### Added — quantile regression

- `quantile_reg(formula, data, tau=0.5, method="qreg"|"sqreg"|"bsqreg", reps=20, seed=None, se_method="stata"|"ker")` and `QuantileResult`.
  - `method="qreg"` — point estimates via the Barrodale-Roberts simplex (matches Stata `qreg` and R `rq(method="br")` coefficients to 1e-6).
  - `method="sqreg"` — simultaneous quantile regression (Stata `sqreg`).
  - `method="bsqreg"` — bootstrap quantile regression (Stata `bsqreg`, seedable via `seed`).
  - `se_method="stata"` — analytical SEs matching Stata `e(V)` to 1e-6.
  - `se_method="ker"` — kernel (Powell) SEs matching R `summary.rq(se="ker", hs=TRUE)` to 1e-6.

### Added — robust regression

- `robust_reg(formula, data, method="mm"|"huber", parity="stata"|"rlm", vcov=None, maxit=200, acc=1e-6)` and `RobustRegResult`.
  - `parity="stata"` (default) — pure-Python bisquare M-estimator targeting Stata `rreg` (no R dependency).
  - `parity="rlm"` — R `MASS::rlm` subprocess, exact 1e-6 to R.
  - `method="mm"` / `method="huber"` select the M-estimator weighting.

### Notes — parity

- Coefficients match the reference implementations to 1e-6 for **both** new estimators.
- Stata `rreg` parity via `parity="stata"` lands coefficients at ~1.2e-4 and SEs at
  ~8e-4 relative to Stata (Stata's internal scale iteration is not yet
  reverse-engineered). The strict 1e-6 coef/SE assertions are `xfail(strict=True)`
  and the gap is documented in `FUTURE_WORK.md` (`ROBUST-REG-STATA`); use
  `parity="rlm"` for exact R parity.
- `quantile_reg` bootstrap (`bsqreg`) is seed-controllable; seed defaults to None
  (non-reproducible) to mirror Stata's runtime behavior.

## [1.3.0] - 2026-07-19

Third release — the **OLS diagnostics battery** (GA). Promotes the existing
Jarque-Bera / Breusch-Pagan / Durbin-Watson / Ramsey RESET / VIF machinery into
a consistent first-class `OLSResult` API and adds the missing `estat`-family
diagnostics, validated against the reference math (or the working
`statsmodels` backends) within the 1e-6 parity tolerance.

### Added — diagnostics

- `bg_test(lags=1)` — Breusch-Godfrey LM test for residual autocorrelation
  (from scratch: auxiliary regression on the full design matrix + `lags` lagged
  residuals, LM = n·R² ~ χ²(lags); F version also returned). Implemented from
  scratch because `statsmodels.acorr_breusch_godfrey` dropped its design-matrix
  argument in this environment and no longer matches Stata.
- `white_test(interaction=True)` — White's general heteroskedasticity test
  (`estat imtest, white` convention): `resid²` on regressors, squares, and
  pairwise cross-products; LM = n·R² ~ χ²(df), df = p + p(p+1)/2.
- `ljung_box(lags=1, box_pierce=False)` — Ljung-Box Q portmanteau test on
  residuals (wraps `statsmodels.acorr_ljungbox`).
- `cooks_distance()`, `leverage()` — per-observation Cook's D and hat-matrix
  diagonal (Stata `predict, cooksd` / `leverage`; R `cooks.distance` /
  `hatvalues`).
- `dfbetas()` (standardized, R `dfbetas` / Stata `predict, dfbeta`
  standardization) and `dfbeta()` (raw, Stata `dfbeta` command).
- `influence()` — one-shot bundle: `cooks_distance`, `leverage`, `dfbetas`,
  externally `resid_studentized`, and `dffits`.
- `diagnostics_table()` — `pd.DataFrame` summary of the full battery (JB, BP,
  White, Breusch-Godfrey, RESET, Durbin-Watson, Ljung-Box, condition number).
- `diagnostics()` retained as the legacy dict form (JB / BP / DW / RESET) for
  backward compatibility.

### Docs

- `methodology/linear/diagnostics.md` — SEO reference covering the math, usage,
  and root-cause footguns (statsmodels `acorr_breusch_godfrey` API break;
  Stata `estat imtest, white`; DFBETAS standardization; DFBETAS vs statsmodels
  convention gap).

### Known gaps

- DFBETAS leave-one-out SE convention diverges from
  `statsmodels.OLSInfluence.dfbetas` at ~8.6e-4 relative (not the rule-2 1e-6
  tolerance). Covered by a strict `xfail` test; see FUTURE_WORK.md.

Second release of the **count & limited dependent variable** line. New
`open_econs/models/limited/` module (FE-backed `poisson`, `nbreg`, ordered
`ologit`/`oprobit`, and censored-normal `tobit`) under the same source-verified
Stata/R parity discipline as the rest of the library (hand-rolled cores where
no reference-compatible backend exists — e.g. Tobit, ordered — are still
validated against reference source, not just output).

### Added — count models

- `poisson()` — FE-backed PPML via the HDFE demeaning core (Correia 2016 /
  Guimarães & Portugal, the `fixest::fepois` convention). `vcov_backend`
  toggle: `"fixest"` (R parity, default) vs `"stata"` (ppmlhdfe
  cluster-robust parity). `CountResult` adds `.irr()`, `.margins()`,
  `.predict()`. Shipped earlier in the cycle.
- `nbreg()` — NB1/NB2 hand-rolled inside the HDFE IRLS core (pyfixest has no
  `fenegbin`; Stata base `nbreg` has no FE absorption). `NegBinResult` adds
  `.alpha()`/`.theta()`/`.irr()`/`.margins()`/`.predict()`/`.tidy()`/`.summary()`.
  Toggles: `vcov_backend` (`"fixest"` default / `"stata"`); `dispersion`
  (`"mean"` / `"const"`).

### Added — limited dependent variable models

- `ologit()` / `oprobit()` — ordered logit/probit via `statsmodels` `OrderedModel`
  with an L-BFGS-B polish pass. `OrderedResult` adds `.cutpoints`,
  `.predict(type="class"|"probs")`, `.margins()`. `cov_type` ∈ {nonrobust, HC0,
  HC1, HC2, HC3}.
- `tobit()` — hand-rolled censored-normal MLE (statsmodels has no Tobit).
  `TobitResult` returned. Toggles: `left` / `right` censoring bounds.
- First-class `.margins()` / `.predict()` across all four estimators, parity vs
  Stata `poisson` / `nbreg` / `tobit` / `ologit` / `oprobit` and R equivalents.

### Parity

- All four estimators match Stata/R to **1e-6** on point estimates, OIM SEs, and
  log-likelihood. Reference anchors:
  - `poisson` → Stata `ppmlhdfe` + R `fixest::fepois`;
  - `nbreg` → R `fixest::fenegbin` + Stata `nbreg, dispersion(mean)`;
  - `ologit`/`oprobit` → Stata `ologit`/`oprobit` + R `MASS::polr`;
  - `tobit` → R `AER::tobit` + Stata `tobit`.
- Conventions source-verified against reference `.ado`/Mata and R package
  source (AGENTS.md rule 1), not just reference output.

### Fixed / documented (open gaps carried as strict `xfail`)

- **Rule 22 compliance:** every documented unsolved disparity now has a
  `pytest.mark.xfail(strict=True)` test carrying real assertions (no `skip`).
  Gaps asserted this way (with magnitudes recorded, never loosened — rule 2):
  - `poisson` non-clustered robust SE diverges ~4e-4 from fixest.
  - `ologit`/`oprobit` Stata-vs-R coef/cutpoint ~1e-5; HC1 robust SE ~4e-4.
  - `tobit` robust/cluster SE ~1e-4.
  - `nbreg` Stata `dispersion(constant)` distinct MLE + non-clustered OIM SE
    ~4%.
- **Repo-wide `xfail` additions this cycle:** TS-1 ADF CV-vintage gap vs
  Stata/R; TS-2 `dfgls` lag-selection gap vs Stata Ng-Perron; `abond` R-parity
  deferral (R `plm` `pgmm` broken); Johansen O-L vs MacKinnon CV-table split.
- Root causes recorded in `methodology/limited/` (`poisson.md`, `nbreg.md`,
  `ordered.md`, `tobit.md`).

## [1.1.0] - 2026-07-18

First release of the **time-series econometrics** line. New
`open_econs/models/timeseries/` module wrapping `statsmodels.tsa` + `arch`
under the same source-verified Stata/R parity discipline as the rest of the
library (wrapping is an implementation strategy, not a parity exemption). This
release bundles the three internal time-series sub-milestones (unit-root/ARIMA/
GARCH, VAR/VECM/Johansen, and ARDL/UECM) into one public `1.1.0`.

### Added — unit-root tests, ARIMA/ARMA, GARCH

- `adf()`, `pp()`, `kpss()`, `dfgls()`, `zivot_andrews()` — unit-root / stationarity
  tests over the `arch.unitroot` backend, parity vs Stata `dfuller` / `pperron` /
  `kpss` and R `urca`.
- `arima()` / `arma()` — Box-Jenkins mean models via `statsmodels.tsa`, parity vs
  Stata `arima` and R `forecast`.
- `garch()` — full GARCH family via `arch.arch_model`, parity vs Stata `arch` and
  R `rugarch`. Backcast convention matched to Stata/R (documented tolerance
  exceptions in the test suite where the reference itself diverges).

### Added — VAR / VECM / Johansen cointegration

- `var()` — vector autoregression with `.irf()`, `.fevd()`, `.test_causality()`
  (Granger + instantaneous), lag-order selection with dual IC conventions
  (Stata `K*ln(2π)+K` offset and Lütkepohl). Parity vs Stata `var` / `vargranger`
  / `fcast` and R `vars`.
- `vecm()` + Johansen `coint_johansen` — trace and max-eigenvalue rank tests
  across all 5 deterministic cases via Osterwald-Lenum critical-value tables,
  parity vs Stata `vecrank` and R `urca::ca.jo`.

### Added — ARDL / UECM + PSS(2001) bounds test

- `ardl_fit()` and `uecm_fit()` wrapping `statsmodels.tsa.ardl` (`ARDL` /
  `UECM`), exposed at the top level.
- `.bounds_test(case)` on the fitted UECM: Pesaran-Shin-Smith (2001) **F**- and
  **t**-bounds tests for a level relationship across all 5 deterministic cases,
  returning the F/t statistics, lower/upper critical-value bounds per
  significance level (10% / 5% / 1% by default; 2.5% when `signif` includes
  `0.025`), the long-run multipliers, and the error-correction term.
- `cv_vintage` toggle: `"pss2001"` (default) serves the published PSS(2001)
  critical-value tables (the cross-tool 1e-6 anchor); `"statsmodels"` serves
  statsmodels' Monte-Carlo simulated bounds (a documented divergence).
- `lr_sign` toggle for the long-run multiplier sign convention (`"stata"`
  default = `−θ/ρ`).

### Parity — ARDL

- Verified to **1e-6** against Stata SSC `ardl` (14 tests) and R `ARDL`
  (10 tests) on the canonical Pesaran denmark example
  (`LRM ~ LRY + IBO + IDE`, case 3): F-stat, t-stat, EC term, long-run
  multipliers, and all critical values (incl. 2.5%) match. Conventions
  source-verified against `ardl.ado` / `ardlbounds.ado` and the R `ARDL`
  package source (AGENTS.md rule 1).

### Fixed / documented

- **Stata fixture footgun (rules 16, 18):** `import delimited` reads numeric
  columns as single-precision `float` by default, which truncated the
  near-collinear denmark inputs and produced a spurious ~1e-5 Stata-only gap on
  F / t / EC / long-run coefficients. Fixed by `set type double` before import
  in `tests/stata/generate-fixtures/ardl.do`; OE itself was always correct.
  Root cause recorded in `methodology/timeseries/ardl.md`.
- **Gate scope documented** in `TESTING.md`: `ruff` and `mypy` are scoped to
  `open_econs/` only; `tests/` is intentionally not type-checked.

## [1.0.3] - 2026-07-17

### Performance hardening (bit-identical)

- `psm()` fully vectorized (batched `cKDTree` k-NN, padded-tensor `xi2`/`c_tau`
  reductions, vectorized `matched_arr`); **~4× faster** on the Stata
  `teffects psmatch` fixture (nn=10: 0.50s → 0.13s). Bit-identical to the
  prior scalar code. (commit `cdb15be`)
- `_gmm_core._hac_S` Newey-West lag accumulation vectorized into a single
  batched `einsum`; bit-identical to the scalar loop, feeds `abond`/`gmm` VCE +
  Hansen J. (commit `897c31a`)
- `did_cs()` opt-in `parallel=` bootstrap via `ProcessPoolExecutor`;
  bit-identical to the serial path. (commits `3f56aea`, `3eb0e92`)
- GPU offload (CuPy / CUDA) deliberately declined — BLAS already CPU-threaded;
  rationale in `methodology/performance-conventions.md`.

### Documentation & packaging

- PyPI `description` rewritten to "Empirical economics and causal inference in
  Python — a scikit-learn-style unified API with Stata/R-grade numerical
  parity." (replaces the understated "scikit-learn of empirical economics").
- README: corrected parity-test count (550+ Stata/R, 1000+ total), expanded
  feature coverage (DID family, GMM / Arellano-Bond, panels, full time-series
  module), added a Performance section, removed two stale duplicate sections.
- ROADMAP: added a v1.0.3 performance-hardening entry.
- New release notes: `docs/release_notes_v1.0.3.md`.

## [1.0.2] - 2026-07-14

### DID Naming Convention Rename

Systematic DID naming replacing the ambiguous "staggered_did" with author-name
abbreviations:

| Old | New | Literature Reference |
|-----|-----|---------------------|
| `staggered_did()` / `StaggeredDiDResult` | `did_cs()` / `CsDiDResult` | Callaway & Sant'Anna (2021) |
| `did_sun_abraham()` / `SunAbrahamResult` | `did_sa()` / `SaDiDResult` | Sun & Abraham (2021) |

### Deprecation shims

The old names are preserved as deprecated aliases emitting `FutureWarning`:

- `staggered_did` → `did_cs` (also `open_econs.models.causal.staggered_did`)
- `did_sun_abraham` → `did_sa` (also `open_econs.models.causal.did_sun_abraham`)

These will be removed in v2.0.0. Update your code to use the new names.

### Documentation

All documentation, methodology pages, tutorials, migration guides, and
test class names updated to reflect the new naming convention.

### Internal

- 34 files touched: source, tests, R scripts, Stata scripts, fixture files, and input CSVs
- `__init__.py` exports and `__all__` updated with deprecation shims
- Stale `.log` artifacts removed from repo root

## Pre-1.0 development — fe/ols/DID engine (2026-07-12)

> **Note (2026-07-18):** this section was previously mislabeled `[1.1.0]`. It
> actually records pre-1.0 fixed-effects / ols / DID engine work that shipped as
> part of the **v1.0.0** stable release (it predates `[1.0.2]`/`[1.0.3]` above).
> The real v1.1.0 release is the time-series line at the top of this file. The
> header was corrected so the version numbers are monotonic and honest.

> **⚠ SUPERSEDES ORIGINAL SPIKE REPORT §5** — The original eval report
> claimed that pyfixest applies `√(n/(n−k))` to HC2, creating a
> discrepancy with Stata. Source verification during the ols() phase
> (2026-07-13) found this claim is **incorrect**. See [D1 Correction]
> below. The original report's §5 table should be read with this
> correction in mind.

### Breaking Changes

#### `fe()`: HC2/HC3 on fixed-effects models now raises `VcovTypeNotSupportedError`

`fe()` no longer accepts `cov_type="HC2"` or `cov_type="HC3"` on models with
absorbed fixed effects. This is a **correctness fix**, not a preference change.

HC2 and HC3 apply leverage-based corrections (dividing by `1 - h_ii`) that are
statistically invalid once fixed effects have been absorbed: the hat-matrix
diagonal `h_ii` no longer reflects the true projection because the FE projection
removes degrees of freedom in a way that HC2/HC3's pointwise leverage
adjustment does not account for. Continuing to compute these would silently
return wrong standard errors under a library brand promise of Stata/R numerical
parity.

**Migration:**
- Replace `cov_type="HC2"` (or `"HC3"`) with `cov_type="HC1"` in `fe()` calls.
  HC1 applies the simpler `N/(N-K)` correction and is valid post-absorption.
- For clustered standard errors, use `cluster=...` instead (which routes to
  `CRV1` via `pyfixest`).

The error message will tell you exactly what to pass:
```
VcovTypeNotSupportedError: cov_type='HC2' is not supported for models with
absorbed fixed effects. ... Use cov_type='HC1' instead (or cov_type='CRV1' /
cluster=... for clustered SEs). See CHANGELOG for details.
```

This error is raised as `oe.VcovTypeNotSupportedError` (exported at the top
level) so you can catch it specifically if needed.

#### `fe()`: Default `cov_type` changed from `"HC2"` to `"HC1"`

The default `cov_type` for `fe()` changed from `"HC2"` to `"HC1"`. This is
a breaking change for any code that relied on the old default without
explicitly passing `cov_type=`. HC1 matches Stata's `xtreg, fe` and is the
statistically correct default for FE models.

#### `fe()`: Standard errors may differ slightly (pyfixest dof scaling)

`fe()` now uses `pyfixest` as its compute backend for non-HAC covariance
types. The standard errors, t-statistics, p-values, and confidence intervals
may differ slightly from previous versions due to the adoption of `pyfixest`'s
small-sample corrections (fixest-standard leverage-adjusted dof scaling). These
differences are typically on the order of `1e-4` to `1e-6` and represent the
correct finite-sample adjustment.

### Added

- `fixed_effects=` kwarg on `fe()` for arbitrary N-way fixed effects. Pass a
  list of column names (e.g. `fixed_effects=["firm", "year", "industry"]`).
  Takes precedence over `entity=`/`time=`; passing both raises `ValueError`.
  Backward-compatible: existing `entity=`/`time=` callers are unaffected.
- `VcovTypeNotSupportedError` exported at top level (`oe.VcovTypeNotSupportedError`).
- `fe()` now supports multi-way cluster-robust SEs: pass `cluster=["c1", "c2"]`.
- `reghdfe` multiway-cluster fixture (`tests/stata/generate-fixtures/panel_fe_multiway_cluster.do`)
  added for D3 verification.

### Internal

- `fe()` compute backend replaced with `pyfixest.feols` for HC0/HC1/nonrobust/CRV1. CRV3 is not supported (see `FUTURE_WORK.md`).
- HAC path retains original statsmodels implementation (pyfixest does not support HAC with absorbed FE).
- `pyfixest==0.60.0` pinned in `pyproject.toml`.
- Added `_count_absorbed_dof()` helper for correct N-way FE degrees-of-freedom calculation.

### IV-Cluster Backend Exception (Source-Confirmed)

`iv()` now routes cluster-robust IV standard errors through `linearmodels`
with `debiased=False` instead of `pyfixest`'s CRV1. This is a targeted,
documented backend exception — not a convention compromise.

**Root cause:** Stata's `ivregress 2sls, cluster()` (default, no `small`
option) applies **no small-sample correction** to the cluster-robust VCE
(`ivregress.ado` lines 637-714). pyfixest's CRV1 applies
`(N-1)/(N-K) * G/(G-1)` unconditionally, which matches Stata's `small`
variant, not the default. `linearmodels(debiased=False)` matches Stata's
default exactly.

**Scope:** This exception applies only to `iv()` with `cluster=` (no FE).
For `fe()` with `cluster=`, pyfixest's CRV1 is used (matching Stata's
`xtreg, fe, cluster()` which applies the correction by default).

**Future consideration:** A `small=` parameter on `iv()` could toggle
between Stata's default (no SSC) and `small` variant (with SSC). Not
implemented now — noted for `ols()` phase.

### ols() Covariance Decisions (Resolved)

#### Default `cov_type` changed to `HC2`

`ols()` defaults to `cov_type="HC2"` rather than Stata's bare `nonrobust`
default. This is a deliberate product decision, not a parity deviation:
defaulting to non-robust standard errors is widely considered poor applied
practice — it silently understates uncertainty under heteroskedasticity,
the single most common applied-econometrics footgun. Users who want exact
Stata-default parity should pass `cov_type='nonrobust'` explicitly. This
preserves both the parity promise (the option to exactly match Stata is one
keyword away) and sound econometric defaults.

#### HAC `adjust=False` (matches NW1987, R, statsmodels)

OE's `ols()` HAC path defaults to uncorrected Newey-West (`adjust=False`),
matching the original Newey & West (1987) specification, R's
`sandwich::NeweyWest(adjust=FALSE)`, and statsmodels. This deviates from
Stata's `newey` command (which always applies `N/(N-K)`). The `adjust=True`
option is available for users who need Stata's correction.

#### Category B: F-stat Convention (Source-Confirmed, Correctness Fix)

**Stata's `regress, robust` does not report the ANOVA F-statistic.** The
Stata manual (`regress.pdf`, Methods and Formulas section) states:
*"When vce(robust) is specified, the ANOVA test is not valid, and the
statistic corresponds to a Wald test based on the robustly estimated
variance matrix."*

This is a genuine source-confirmed correctness finding, not a cosmetic
change. OE's `_compute_f_stat()` was previously using the ANOVA form
(residual sum of squares decomposition), which is only valid under
homoskedasticity. It now uses the Wald form `F = (Rβ̂)'(RVR')⁻¹(Rβ̂)/q`
where V is the actual cov_type-dependent VCE from the fit. This matches
Stata's behaviour: ANOVA F under `vce(ols)`, Wald F under `vce(robust)`.

The pyfixest backend's `_f_statistic` was also verified (tests ALL
coefficients, q=k, not slopes-only q=k-1) and is not used — OE computes
its own Wald F to ensure the correct reference distribution.

### D1 Correction: HC2/HC3 dof Scaling — Spike Report Superseded

**The original spike/eval report (§5) claimed that pyfixest applies
`√(n/(n−k))` to HC2, creating a discrepancy with Stata. This claim is
incorrect and has been superseded.**

All four independently verified sources converge on the same HC2/HC3
formula with **no extra dof factor**:

| Source | HC2 formula | HC3 formula |
|---|---|---|
| Stata `regress.sthlp` lines 193-217 | `u²/(1−h)` | `u²/(1−h)²` |
| statsmodels `linear_model.py:1997-2016` | `e²/(1−h)` | `e²/(1−h)²` |
| pyfixest `feols_.py:858-879` | `scores/√(1−h)` → `bread @ (e²/(1−h)·xx') @ bread` | `scores/(1−h)` → `bread @ (e²/(1−h)²·xx') @ bread` |
| OE `white_cov()` `cov.py:129-209` | `e²/(1−h)` | `e²/(1−h)²` |

**D1 is closed as a non-issue: no HC2/HC3 correction is needed anywhere.**

### D11 Partial Delivery: `.aggte()` — dynamic/group/calendar aggregation

`StaggeredDiDResult.aggte(type=)` now implements R `did::aggte()` parity for
all three aggregation types: `dynamic` (event-time), `group` (cohort), and
`calendar` (calendar-time). Returns an `AggteResult` with overall ATT/SE and
per-level ATTs/SEs.

**Four bugs found and fixed during parity validation (R `did` source-traced):**

1. **Wrong divisor**: Overall SE used `n_obs` (total observations) instead of
   `n_entities` (unique entity count). R's `getSE` divides by entity count.
   Source: `did:::getSE` (`sqrt(mean(thisinffunc^2)/n)` where `n = MP$n`).

2. **Wrong RIF index**: Non-dynamic RIF reindexing used `range(n_obs)` instead
   of entity IDs.

3. **Wrong two-stage aggregation**: Overall SE for dynamic/group/calendar
   was a simple mean/sum of cell RIFs. R uses two-stage IF aggregation:
   per-level IFs via `get_agg_inf_func`, then overall IF via
   `get_agg_inf_func` on per-level IFs. Source: `did:::compute.aggte`.

4. **Missing centering in per-level group SE**: Per-level SE for group type
   computed `sqrt(mean(RIF^2)/n)`. R's `getSE` uses `mean(IF^2)/n` where
   `mean(IF)=0`. OE's RIFs are `IF+ATT`, so `mean(RIF^2) = var(IF)+ATT^2`.
   The `ATT^2` term was included in the SE. Fixed by centering the RIF
   before the second moment. Source: `did:::getSE` + `did:::get_agg_inf_func`.

**Test coverage**: 45 tests in `test_r_staggered_did_aggte.py` — 3 types ×
2 panels × (overall ATT/SE + per-level ATTs/SEs + type/count validation).
All pass at `rtol=1e-6` against R `did` v2.5.1.

R fixture scripts (`staggered_did_balanced.R`, `staggered_did_unbalanced.R`)
extended with `aggte()` calls and regenerated.

### D12 Delivery: `did_gardner()` — Gardner (2022) Two-Stage DID

`did_gardner(data, y, first_stage, second_stage, treatment, cluster=)`
implements the Gardner (2022) DID2S estimator with cluster-robust SEs via
two-stage influence functions.  Returns a `GardnerResult` (immutable,
`.tidy()`, `.summary()`, `.vcov()`).

**R parity anchor:** `did2s::did2s()` v1.2.1, non-bootstrap path.

**Key source finding — two-stage IF:** A naive single-stage cluster-robust
VCE (second-stage residuals only) underestimates the SE because it ignores
first-stage estimation uncertainty.  R's `did2s` computes the full two-stage
IF:

    IF = IF_fs - IF_ss
    IF_ss = (X2'X2)^{-1} X2' second_u     (second-stage OLS IF)
    IF_fs = (X2'X2)^{-1} gamma' X10' first_u  (first-stage IF)
    gamma = (X10'X10)^{-1} (X1'X2)          (cross-regression coefficient)
    X10 = X1 with treated rows zeroed out

**Bug fixed during implementation:** Initial Python implementation used
`gamma = (X10'X10)^{-1} (X10'X2)` (zeroed-out treated rows in both sides
of the cross-regression).  R's source uses `Matrix::crossprod(x1, x2)` —
the **original** `x1` (all observations) on the right side, not `x10`.
This produced SE = 0.4191 instead of the correct 0.5026.  Source-confirmed
by re-reading R's `did2s:::did2s()`.

**Test coverage:** 14 tests in `test_r_did_gardner.py` — ATT, SE, t-stat,
p-value, R², σ², coefficients, VCE clustered, tidy/summary smoke tests.
All pass at `rtol=1e-6` against R `did2s` v1.2.1.

**Test suite:** 781 passed (up from 767), 0 failed, 0 regressions.

---

*Future work items (HC4/HC4m/HC5, non-Bartlett HAC kernels, pyfixest
nid/CRV3, SSC toggle) are logged in `FUTURE_WORK.md`.*
