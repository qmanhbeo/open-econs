# Parity with Stata and R

verimetrics is checked against the output of Stata and R on every push,
in CI on Python 3.10 and 3.13 and on the oldest supported dependency
versions.

**388 reference tests run in CI:** 150 against Stata and 238 against R.
Most quantities are compared at an absolute or relative tolerance of
1e-6 or tighter. Where a comparison is looser, the notes say which
quantity and why.

This page is generated from the tests by
[`.github/scripts/build_parity_page.py`](../.github/scripts/build_parity_page.py),
and a test fails when it is out of date, so the counts and tolerances
below are the ones CI runs. *Tolerance* is the range of tolerances used
in the test files for that row, including checks of secondary
quantities.

## How each side is checked

- **Stata run:** the `.do` file in `tests/stata/generate-fixtures/` was run in
  Stata (17, MP) and its output is committed; the test reads that output.
- **R run:** the same for the R script in `tests/r/generate-fixtures/`; some
  R output is produced on GitHub's runners by `.github/workflows/r-fixtures.yml`.
- **Stata manual:** the test reproduces a worked example printed in a Stata
  manual, on Stata's own example data (downloaded from stata-press.com at
  test time, not redistributed), and checks every printed digit.
- **Reduced model:** Stata omits a collinear regressor and then reports the
  model without it, so the test adds a collinear column to data that has a
  Stata run and expects that run's numbers.

The *Stata check* column says which applies to each row.

11 more Stata tests (the wild cluster bootstrap and collinear designs) are written but skip until
their `.do` files are run in Stata, so they are not counted above.

## Linear models

| Estimator | Stata | Stata check | R | Tests (Stata / R) | Tolerance | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `ols` (iid, robust, cluster, HAC) | `regress`, `newey` | Stata run | `lm` + `sandwich` | 5 / 49 | 1e-8 to 1e-4 | The F statistic is compared at 1e-4. |
| OLS diagnostics (White, Breusch-Godfrey, Cook's distance, DFBETAS, leverage, Ljung-Box) | `estat imtest`, `estat bgodfrey`, `predict`, `wntestq` | Stata run | `lmtest`, `stats` (R 4.6.1) | 4 / 6 | 1e-6 to 1e-4 | Cook's distance and DFBETAS are compared with Stata at 1e-4: Stata accumulates them in a different floating-point order (largest absolute gap about 4e-8). |
| `fe`, `PanelContext` (within, random effects, first differences, Hausman) | `xtreg, fe` / `re`, `hausman`, `reghdfe` | Stata run | none | 20 / - | 1e-10 to 1e-4 | Two-way clustered standard errors (against `reghdfe`) are compared at 1e-4. |
| `fe(weights=)`, and HC0 with fixed effects | none | - | `fixest::feols` | - / 10 | 1e-10 to 1e-6 | Also `iv` with both weights and fixed effects. |
| `fe(vcov="HAC")` (Driscoll-Kraay style) | none | - | manual `sandwich` computation | - / 1 | 1e-8 to 1e-6 | Also checked against statsmodels `cov_nw_groupsum`. |
| `iv` (2SLS, fixed-effects IV) | `ivregress 2sls`, `xtivreg, fe` | Stata run; Stata manual ([R] ivregress postestimation, [XT] xtivreg) | `AER::ivreg` + `sandwich`, `fixest::feols` | 9 / 95 | 1e-10 to 1e-6 | The first-stage F and Cragg-Donald statistic reproduce every digit printed in the manual. That example's data (1980 US Census, 50 states) is included. |
| `gmm` | `gmm` (Stata 17) | Stata run | `gmm` 1.9-1 | 10 / 12 | 1e-6 to 1e-3 | R's HAC standard errors are compared at 1e-3: R takes them from different residuals than its own coefficients, and verimetrics keeps one consistent weighting matrix. |
| `abond` (Arellano-Bond) | `xtabond2` 3.7.2 | Stata run | none | 16 / - | 1e-6 to 5e-3 |  |
| `quantile_reg` | `qreg`, `bsqreg` | Stata run | `quantreg::rq` | 4 / 2 | 1e-6 | Bootstrap standard errors use different random draws, so they are compared loosely (1e-2 plus 10 percent). |
| `robust_reg` | `rreg` | Stata run | `MASS::rlm` | 2 / 3 | 1e-6 to 1e-5 | The R scale and weights are compared at 1e-5. |
| `nls` | none | - | `nls` | - / 1 | 1e-5 to 1e-4 | Coefficients at 1e-4 and standard errors at 1e-5 against R; also checked against `scipy.optimize.curve_fit`. |
| `boottest` (wild cluster bootstrap) | `boottest` (SSC) | not yet: the .do file waits for a Stata run | `fwildclusterboot` 0.14.3 | 0 / 5 | 1e-12 to 1e-6 | The R check is exact: with 8 and 12 clusters every sign vector is enumerated. The bootstrap results printed in the boottest paper and the Stata manual all use random draws, so they cannot be matched to 1e-6. |
| Collinear regressors (which one is omitted) | `regress`, `xtreg, fe` | reduced model; Stata manual ([XT] xtreg); the direct .do run is waiting | none | 6 / - | 1e-6 | Stata omits the later of two collinear regressors ([P] _rmcoll) and then reports the reduced model, so adding a collinear column to data with a Stata fixture must give that fixture's numbers. The [XT] xtreg example (nlswork, grade and race omitted) matches to every printed digit; it downloads Stata's dataset, which is not redistributed here. |
| `oaxaca` (Blinder-Oaxaca) | `oaxaca` 4.1.1 (Jann) | Stata run | none | 6 / - | 1e-6 | Point estimates only; Stata's delta-method standard errors are not compared yet. |

## Limited dependent variables

| Estimator | Stata | Stata check | R | Tests (Stata / R) | Tolerance | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `logit`, `probit` | `logit`, `probit` | Stata run | none | 2 / - | 1e-6 |  |
| `mlogit` | `mlogit` | Stata run | `nnet::multinom` | 3 / 1 | 1e-8 to 1e-3 | R coefficients only, at 1e-3: `nnet` stops its optimiser earlier. |
| `ologit`, `oprobit` | `ologit`, `oprobit` | Stata run | `MASS::polr` | 3 / 6 | 1e-6 |  |
| `tobit` | `tobit` | Stata run | `AER::tobit` | 4 / 2 | 1e-6 |  |
| `poisson` (PPML with fixed effects) | `ppmlhdfe` 2.3.3 | Stata run | `fixest::fepois` | 2 / 3 | 1e-6 |  |
| `nbreg` | `nbreg` | Stata run | `MASS::glm.nb`, `fixest::fenegbin` | 3 / 2 | 1e-6 |  |

## Causal inference

| Estimator | Stata | Stata check | R | Tests (Stata / R) | Tolerance | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `did`, `event_study` | `regress` with interactions | Stata run | `fixest::feols` | 4 / 4 | 1e-6 to 2e-2 | Stata event-study p-values far in the tails are compared at 1e-4. The R DiD standard error is compared at 2e-2 because fixest uses another small-sample formula; the Stata test checks it at 1e-6. |
| `did_cs` (Callaway-Sant'Anna) | `csdid` | Stata run | `did::att_gt`, `did::aggte` | 2 / 9 | 1e-6 |  |
| `did_sa` (Sun-Abraham) | none | - | `fixest::sunab` 0.14.2 | - / 6 | 1e-6 |  |
| `did_gardner` (two-stage DiD) | none | - | `did2s` 1.2.1 | - / 2 | 1e-6 |  |
| `rdd` | `rdrobust` | Stata run | none | 2 / - | 5e-8 to 1e-7 |  |
| `density_test` | `rddensity` | Stata run | none | 2 / - | 1e-8 to 1e-6 |  |
| `psm` (effect on everyone and on the treated) | `teffects psmatch` | Stata run | `Matching::Match` | 12 / 8 | 1e-9 to 1e-6 | Includes nine published Stata results with tied scores, to every printed digit. |
| `cem` | `cem` (SSC) | Stata run | none | 5 / - | 1e-12 |  |
| `balance` | `ttest, unequal`; `pstest`-style weights | Stata run | none | 4 / - | 1e-12 to 1e-3 | The `balance()` table rounds to 4 decimals, so it is compared at 1e-3; the p-values at 1e-12. |
| `rosenbaum_bounds` | `rbounds` 1.1.6 | Stata run | none | 1 / - | 1e-6 |  |
| `synth`, `placebo_space`, `placebo_time` | none | - | `Synth` | - / 5 | 1e-3 to 5e-2 | Donor weights and gap paths are compared with R at 1e-2: the weights solve a non-convex problem, and R and verimetrics stop at slightly different points. |

## Time series

| Estimator | Stata | Stata check | R | Tests (Stata / R) | Tolerance | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `adf`, `pp`, `kpss`, `dfgls`, `zivot_andrews` | `dfuller`, `pperron` | Stata run | `urca` | 5 / 6 | 1e-9 to 2e-5 | `kpss` and `zivot_andrews` are checked against R only; one PP statistic at 2e-5. |
| `arima`, `arma` | `arima` | Stata run | `stats::arima` | 1 / 1 | 1e-6 to 1e-4 | Log-likelihoods at 1e-6; coefficients at 1e-4 (numerical optimiser). |
| `garch` | `arch` | Stata run | `rugarch` | 1 / 1 | 6e-3 | Compared at 6e-3: the likelihood is flat near the optimum. |
| `var_fit`, `var_select_order` | `var`, `varsoc` | Stata run | `vars::VARselect` | 1 / 1 | 1e-6 |  |
| `granger_causality`, `instantaneous_causality` | none | - | `vars::causality` | - / 2 | 1e-10 to 1e-2 | F statistics and p-values at 1e-4; a check that the Wald and F p-values agree uses 1e-2. |
| `johansen_cointegration` | `vecrank` | Stata run | `urca::ca.jo` | 8 / 3 | 1e-6 to 1e-4 | R is compared at 1e-4. |
| `vecm_fit`, `vec2var` | none | - | structure only | - / 1 | exact | No numerical VECM check yet: the R fixture stores no VECM estimates. |
| `ardl_fit`, `uecm_fit`, `bounds_test` | `ardl` 1.0.6 | Stata run | `ARDL` 0.2.5 | 3 / 1 | 1e-6 |  |

## Not checked yet

- `ols` against R `lm` / `fixest` and `logit` / `probit` against R `glm`: only the Stata side is checked.
- `abond`, `rdd` and `density_test` against R: only the Stata side is checked.
- `did_cs(vcov="HAC")`: a project convention with no Stata or R counterpart; it warns when used.
- `quantile_reg` analytic standard errors are checked for `vcov="iid"` only, the one type it offers; `PanelContext.re` keeps classical standard errors by default until a robust default is checked against Stata.

## Check it yourself

```bash
git clone https://github.com/qmanhbeo/verimetrics
cd verimetrics
pip install -e ".[dev]"
pytest -m "stata or r"
```

The Stata `.do` files are in `tests/stata/generate-fixtures/` and the R
scripts in `tests/r/generate-fixtures/`, so the reference numbers can be
regenerated from scratch.
