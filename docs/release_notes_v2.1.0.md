# verimetrics 2.1.0

Replicates three more published papers, fixes the bugs that turned up on the
way, and adds weights to `vm.iv`. Upgrade with `pip install -U verimetrics`.

## Which models to re-run

These gave wrong numbers in every earlier release, without an error:

- **`ols` with `weights=` and HAC or two-way clustered errors.** The weights were
  ignored, so the coefficients were unweighted too.
- **`ols` R-squared, adjusted R-squared, root MSE, log-likelihood, AIC and BIC**
  with weights or without an intercept. Coefficients and standard errors were
  right.
- **`ols` with `vcov="HC0"`, `"HC2"` or `"HC3"`.** Standard errors were too large by
  a factor of sqrt(N/(N-K)). The default, HC1, was right.
- **`mlogit` with `cluster=` and missing data.** Rows were given another row's
  cluster.
- **Clustered errors when some cluster identifiers are missing** (`mlogit`,
  `tobit`, `gmm`, `did`). Those rows were kept; they are now dropped with a
  warning, as in Stata.

## New

- **`vm.iv(..., weights=)`**: weighted 2SLS, as Stata `ivregress 2sls [aw=w]`. Not
  available together with fixed effects yet.
- **[Paper replications](https://github.com/qmanhbeo/verimetrics/blob/main/replication/README.md)**, each a single Python file that
  compares every number with the printed one:
  - Autor, Dorn and Hanson (2013), *The China Syndrome*: 60 of 60 match.
  - Card and Krueger (1994), *Minimum Wages and Employment*: 77 of 85.
  - Dehejia and Wahba (1999), *Training Programs* (regression columns): 11 of 12.

## Also fixed

- Data with repeated row labels, as `pd.concat([before, after])` makes, no longer
  crashes the estimators.
- `tobit(cluster=)` with missing data, `ols` with zero weights, and `poisson` with
  pyfixest 0.60 and single-observation groups no longer crash.
- Fitted values of `tobit`, `ologit`, `oprobit`, `mlogit`, `nbreg` and `robust_reg`
  keep the data's row labels.

354 tests against Stata and R output run in CI (134 Stata, 220 R). The full list of
changes is in the [CHANGELOG](https://github.com/qmanhbeo/verimetrics/blob/main/CHANGELOG.md).
