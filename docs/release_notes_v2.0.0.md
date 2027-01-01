# verimetrics 2.0.0

verimetrics reproduces Stata and R results in Python, checked to 1e-6 in CI.
2.0 makes every breaking change at once, so the 2.x line can stay stable.
**open-econs is now verimetrics.** Install with `pip install verimetrics` and
import with `import verimetrics as vm` (was `import open_econs as oe`). The
`open-econs` package stays at 1.x and points here.

Upgrading from 1.x: see [what changed in 2.0](https://github.com/qmanhbeo/verimetrics/blob/main/docs/migrating_to_2.0.md).

## Highlights

- **Robust standard errors by default.** HC1 (Stata's `vce(robust)`) for
  linear and maximum-likelihood models, clustered on the entity for panel
  estimators. `vcov="iid"` gives Stata's plain defaults.
- **One `vcov=` argument** on every estimator, with one vocabulary:
  `"iid"`, `"HC0"`–`"HC3"`, `"cluster"`, `"HAC"`.
- **`vm.etable()`**: regression tables for papers, with stars, fixed-effect
  rows and export to LaTeX (booktabs), Markdown and HTML.
- **`vm.boottest()`**: the wild cluster restricted bootstrap for few
  clusters, matching R `fwildclusterboot` (equal p-values, interval bounds
  to 1e-9). Fits with fewer than 30 clusters now point to it.
- **Collinear regressors are omitted, as Stata and R do**, with a warning and
  `result.omitted`. In 1.x, `nbreg`, `tobit`, `quantile_reg` and `gmm`
  returned arbitrary numbers for such models, and `fe` and `poisson`
  crashed.
- **One set of `tidy()` columns** (`term`, `estimate`, `std_error`,
  `statistic`, `p_value`, `conf_low`, `conf_high`) across every table.
- **Typed errors**: `vm.SpecificationError`, `vm.DataError`,
  `vm.CollinearityError`, `vm.ConvergenceError`, still catchable as
  `ValueError` / `RuntimeError`.
- **One `convention="stata"` / `"r"` switch** where Stata and R use
  different small-sample factors.
- **Keyword-only options** and one name per concept (`outcome=`, `reps=`).

## Fixes that change numbers

- `logit`, `probit` and `mlogit` robust and cluster standard errors now use
  Stata's small-sample factors and match Stata at 1e-6.
- `oaxaca` two-fold standard errors were swapped between the explained and
  unexplained parts.
- `ols(cluster=["firm"])` used HC2 instead of clustering.
- `logit`, `probit` and `mlogit` stop with `ConvergenceError` instead of
  returning an unconverged fit.
- A negative estimated variance gives a NaN standard error with a warning,
  not a standard error of 0.

## Documentation

Every tutorial was rewritten for 2.0 and now runs in CI, along with the
README examples. The Stata and R cheat sheets are updated.

## Reference checks

250 tests against committed Stata and R output (132 Stata, 118 R), at 1e-6
or tighter, on Python 3.10 and 3.13 and on the oldest supported dependencies.

The full list of changes is in the [CHANGELOG](https://github.com/qmanhbeo/verimetrics/blob/main/CHANGELOG.md).
