# Migrating from open-econs 1.x to verimetrics 2.0

open-econs is now called **verimetrics**. 2.0 is the first release under the
new name, so moving to 2.0 also means switching packages:

```bash
pip uninstall open-econs
pip install verimetrics
```

```python
import verimetrics as vm   # was: import open_econs as oe
```

Every function keeps its name (`oe.ols` is `vm.ols`), apart from the 2.0
changes below. The `open-econs` package stays on PyPI at 1.x and warns on
import that the project moved.


2.0 makes every breaking change in one release, so later versions can stay
stable. Most code needs three edits: `cov_type=` becomes `vcov=`, options
become keyword arguments, and `tidy()` columns get new names. This page lists
every change; [CHANGELOG.md](../CHANGELOG.md) has the details.

## Checklist

1. Replace `cov_type=` with `vcov=` (and `vce=` in `rdd`, `robust=` in
   `abond`).
2. Decide whether you want the new robust defaults. To reproduce 1.x numbers
   for a model whose default moved, pass the old value (table below).
3. Pass every option by keyword: `vm.rdd(df, outcome="y", running="x",
   cutoff=0.0)`, not `vm.rdd(df, "y", "x", 0.0)`.
4. Rename `y=` to `outcome=` and `bootstrap_n=` / `bootstrap_reps=` to
   `reps=`.
5. Replace `debiased=`, `vcov_backend=`, `se_method=` and `parity=` with
   `convention="stata"` or `convention="r"`.
6. Update code that reads `tidy()` columns (`Coef` is now `estimate`, and so
   on).
7. Replace removed names: `vm.Context`, `staggered_did`, `did_sun_abraham`,
   the `y ~ x | z` IV formula and `OLSResult.diagnostics()`.

## Standard errors: `vcov=`

| 1.x | 2.0 |
| --- | --- |
| `cov_type="nonrobust"` | `vcov="iid"` (`"nonrobust"` still accepted) |
| `cov_type="HC1"` | `vcov="HC1"` |
| `cov_type="cluster", cluster="firm"` | `cluster="firm"` (`vcov` defaults to `"cluster"`) |
| `cov_type="HAC", lags=2` | `vcov="HAC", lags=2` |
| `rdd(..., vce="ehw")` | `rdd(..., vcov="ehw")` (or `"HC0"`; `"nn"` is the default) |
| `abond(..., robust=True)` | `abond(..., vcov="robust")` (now the default) |
| `result.cov_type` | `result.vcov_label` (text) or `result.vcov_type` (token) |

`cluster=` together with a non-cluster `vcov=` is now an error. 1.x silently
ignored the cluster.

### Defaults that moved

Robust standard errors are now the default: HC1 (Stata's `vce(robust)`) for
linear and maximum-likelihood models, clustered on the entity for panel
estimators.

| Estimator | 1.x default | 2.0 default | For the 1.x numbers |
| --- | --- | --- | --- |
| `ols`, `did`, `event_study`, `nls`, `mlogit` | HC2 | HC1 | `vcov="HC2"` |
| `logit`, `probit`, `ologit`, `oprobit`, `tobit` | non-robust | HC1 | `vcov="iid"` |
| `fe(entity=...)` | HC1 | cluster on entity | `vcov="HC1"` |
| `abond` | non-robust | robust | `vcov="iid"` |
| `poisson`, `nbreg` | R fixest factors | Stata factors | `convention="r"` |

`quantile_reg` (only `"iid"`) and `PanelContext.re` (`"iid"`) keep their
defaults.

Two fixes change numbers even where you set `vcov=` yourself:

- `logit`, `probit` and `mlogit` robust and cluster standard errors now use
  Stata's small-sample factors, so they match Stata at 1e-6. 1.x used
  statsmodels' factors.
- `ols(cluster=["firm"])` (a one-element list) used HC2 in 1.x. It now
  clusters on `firm`.

## Call shape

- Formula estimators take `formula` and `data` by position and everything
  else by keyword. Data-first estimators (`did_cs`, `did_sa`,
  `did_gardner`, `rdd`, `density_test`, `psm`, `cem`, `balance`, `synth`,
  `ardl_fit`, `uecm_fit`, `ardl_select_order`) take only `data` by
  position.
- The outcome column is `outcome=` everywhere (was `y=` in `did_cs`,
  `did_sa`, `did_gardner`, `rdd` and the ARDL functions).
- Bootstrap replications are `reps=` (was `bootstrap_n=` in `oaxaca` and
  `bootstrap_reps=` in `did_cs`).
- `seed=` takes an int or a `numpy.random.Generator`. An int gives the same
  draws as 1.x.
- `did_cs` also takes `cohort=` (first treated period, as Stata `csdid`'s
  `gvar` and R `did`'s `gname`) instead of a 0/1 `treatment=`.

| 1.x | 2.0 |
| --- | --- |
| `vm.rdd(df, "y", "x", 0.0)` | `vm.rdd(df, outcome="y", running="x", cutoff=0.0)` |
| `vm.did_cs(df, y="y", ...)` | `vm.did_cs(df, outcome="y", ...)` |
| `vm.synth(df, "y", "A", donors, ...)` | `vm.synth(df, outcome="y", treated_unit="A", donor_pool=donors, ...)` |
| `vm.iv(..., debiased=True)` | `vm.iv(..., convention="r")` |
| `vm.poisson(..., vcov_backend="stata")` | `vm.poisson(...)` (the default) |
| `vm.poisson(..., vcov_backend="fixest")` | `vm.poisson(..., convention="r")` |
| `vm.quantile_reg(..., se_method=...)` | `vm.quantile_reg(..., convention="stata" / "r")` |
| `vm.robust_reg(..., parity="r")` | `vm.robust_reg(..., convention="r")` |

## `tidy()` columns

Every coefficient or effect table has the same seven columns:

| 1.x | 2.0 |
| --- | --- |
| `Variable` | `term` |
| `Coef` (also `dy/dx`, `IRR`, `coef`) | `estimate` |
| `Std Err` (also `std_err`) | `std_error` |
| `t` / `z` | `statistic` |
| `P>\|t\|` / `P>\|z\|` (also `pvalue`) | `p_value` |
| `0.025` / `ci_lower` | `conf_low` |
| `0.975` / `ci_upper` | `conf_high` |

Identifying columns come first (`outcome` in `mlogit`) or after the seven
(`cohort`, `time`, `lead` in the `did_cs` tables). Test results use
`statistic` and `p_value`; `hausman().tidy()` is one row; other tables use
snake_case (`gamma`, `donor`, `weight`). `summary()` still prints Stata's
labels.

`oaxaca` two-fold standard errors were swapped in 1.x (explained showed the
unexplained part's SE, and the reverse). 2.0 fixes this.

## Errors, warnings and collinear regressors

- Errors are typed: `vm.SpecificationError` and `vm.DataError` (both
  `ValueError`), `vm.CollinearityError` and `vm.ConvergenceError` (both
  `RuntimeError`). Existing `except ValueError` / `except RuntimeError`
  still work, except that "too few observations" is now a `DataError`.
- Collinear regressors are omitted with a `CollinearityWarning`, as Stata
  and R do, and listed in `result.omitted`. 1.x refused the model (`ols`,
  `logit`, `probit`, `mlogit`), crashed (`fe`, `poisson`) or returned
  arbitrary numbers (`nbreg`, `tobit`, `quantile_reg`, `gmm`). Pass
  `collinear="raise"` to stop instead.
- `logit`, `probit` and `mlogit` raise `ConvergenceError` when the
  optimiser does not converge. 1.x returned the last iterate.
- A clearly negative variance gives a NaN standard error and a
  `NumericalWarning`. 1.x reported a standard error of 0.
- Fits with fewer than 30 clusters warn with `FewClustersWarning`; see
  `vm.boottest` below.
- Warnings about experimental conventions (such as `did_cs(vcov="HAC")`)
  are `ConventionWarning`.

## Removed

| Removed | Use instead |
| --- | --- |
| `vm.Context` | the top-level functions, or `vm.PanelContext` / `vm.TimeSeriesContext` |
| `PanelContext.ols`, `.logit`, `.probit` | `vm.ols`, `vm.logit`, `vm.probit` |
| `vm.staggered_did` | `vm.did_cs` |
| `vm.did_sun_abraham` | `vm.did_sa` |
| IV formula `y ~ x \| z` | `y ~ 1 \| x ~ z` |
| `OLSResult.diagnostics()` | `OLSResult.diagnostics_table()` |

## New in 2.0

- `vm.etable()`: regression tables across models, with LaTeX, Markdown and
  HTML export.
- `vm.boottest()`: the wild cluster restricted bootstrap for few clusters,
  matched to R `fwildclusterboot`.
- `result.omitted`, `result.n_dropped` and `result.convention` on every
  result.
