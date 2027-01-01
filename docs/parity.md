# Parity with Stata and R

verimetrics is checked against the output of Stata and R on every push.
The reference numbers were produced by running the Stata and R commands
below on the same data; they are committed to the repository, and the
tests compare verimetrics with them in CI on Python 3.10 and 3.13 and
on the oldest supported dependency versions.

**236 reference tests run in CI:** 125 against Stata and 111 against R.
Most quantities are compared at an absolute or relative tolerance of
1e-6 or tighter. Where a comparison is looser, the notes say which
quantity and why.

This page is generated from the tests by
[`.github/scripts/build_parity_page.py`](../.github/scripts/build_parity_page.py),
and a test fails when it is out of date, so the counts and tolerances
below are the ones CI runs. *Tolerance* is the range of tolerances used
in the test files for that row, including checks of secondary
quantities.

11 more Stata tests (the wild cluster bootstrap and collinear designs) are written but skip until
their Stata output is generated, so they are not counted above.

## Linear models

| Estimator | Stata | R | Tests (Stata / R) | Tolerance | Notes |
| --- | --- | --- | --- | --- | --- |
| `ols` (iid, robust, cluster, HAC) | `regress`, `newey` | none | 5 / - | 1e-7 to 1e-4 | The F statistic is compared at 1e-4. |
| OLS diagnostics (White, Breusch-Godfrey, Cook's distance, DFBETAS, leverage, Ljung-Box) | `estat imtest`, `estat bgodfrey`, `predict`, `wntestq` | `lmtest`, `stats` (R 4.6.1) | 4 / 6 | 1e-6 to 1e-4 | Cook's distance and DFBETAS are compared with Stata at 1e-4: Stata accumulates them in a different floating-point order (largest absolute gap about 4e-8). |
| `fe`, `PanelContext` (within, random effects, first differences, Hausman) | `xtreg, fe` / `re`, `hausman`, `reghdfe` | none | 20 / - | 1e-10 to 1e-4 | Two-way clustered standard errors (against `reghdfe`) are compared at 1e-4. |
| `fe(vcov="HAC")` (Driscoll-Kraay style) | none | manual `sandwich` computation | - / 1 | 1e-8 to 1e-6 | Also checked against statsmodels `cov_nw_groupsum`. |
| `iv` (2SLS, fixed-effects IV) | `ivregress 2sls`, `xtivreg, fe` | `AER::ivreg` + `sandwich` | 6 / 25 | 1e-10 to 1e-6 |  |
| `gmm` | `gmm` (Stata 17) | `gmm` 1.9-1 | 10 / 12 | 1e-6 to 1e-3 | R's HAC standard errors are compared at 1e-3: R takes them from different residuals than its own coefficients, and verimetrics keeps one consistent weighting matrix. |
| `abond` (Arellano-Bond) | `xtabond2` 3.7.2 | none | 12 / - | 1e-6 |  |
| `quantile_reg` | `qreg`, `bsqreg` | `quantreg::rq` | 4 / 2 | 1e-6 | Bootstrap standard errors use different random draws, so they are compared loosely (1e-2 plus 10 percent). |
| `robust_reg` | `rreg` | `MASS::rlm` | 2 / 3 | 1e-6 to 1e-5 | The R scale and weights are compared at 1e-5. |
| `nls` | none | `nls` | - / 1 | 1e-5 to 1e-4 | Coefficients at 1e-4 and standard errors at 1e-5 against R; also checked against `scipy.optimize.curve_fit`. |
| `boottest` (wild cluster bootstrap) | `boottest` (SSC) (waiting for a Stata run) | `fwildclusterboot` 0.14.3 | 5 / 5 | 1e-12 to 1e-6 |  |
| Collinear regressors (which one is omitted) | `regress`, `xtreg, fe` (waiting for a Stata run) | none | 6 / - | 1e-6 |  |
| `oaxaca` (Blinder-Oaxaca) | `oaxaca` 4.1.1 (Jann) | none | 6 / - | 1e-6 | Point estimates only; Stata's delta-method standard errors are not compared yet. |

## Limited dependent variables

| Estimator | Stata | R | Tests (Stata / R) | Tolerance | Notes |
| --- | --- | --- | --- | --- | --- |
| `logit`, `probit` | `logit`, `probit` | none | 2 / - | 1e-6 |  |
| `mlogit` | `mlogit` | `nnet::multinom` | 3 / 1 | 1e-8 to 1e-3 | R coefficients only, at 1e-3: `nnet` stops its optimiser earlier. |
| `ologit`, `oprobit` | `ologit`, `oprobit` | `MASS::polr` | 3 / 6 | 1e-6 |  |
| `tobit` | `tobit` | `AER::tobit` | 4 / 2 | 1e-6 |  |
| `poisson` (PPML with fixed effects) | `ppmlhdfe` 2.3.3 | `fixest::fepois` | 2 / 3 | 1e-6 |  |
| `nbreg` | `nbreg` | `MASS::glm.nb`, `fixest::fenegbin` | 3 / 2 | 1e-6 |  |

## Causal inference

| Estimator | Stata | R | Tests (Stata / R) | Tolerance | Notes |
| --- | --- | --- | --- | --- | --- |
| `did`, `event_study` | `regress` with interactions | `fixest::feols` | 4 / 4 | 1e-6 to 2e-2 | Stata event-study p-values far in the tails are compared at 1e-4. The R DiD standard error is compared at 2e-2 because fixest uses another small-sample formula; the Stata test checks it at 1e-6. |
| `did_cs` (Callaway-Sant'Anna) | `csdid` | `did::att_gt`, `did::aggte` | 2 / 9 | 1e-6 |  |
| `did_sa` (Sun-Abraham) | none | `fixest::sunab` 0.14.2 | - / 6 | 1e-6 |  |
| `did_gardner` (two-stage DiD) | none | `did2s` 1.2.1 | - / 2 | 1e-6 |  |
| `rdd` | `rdrobust` | none | 2 / - | 5e-8 to 1e-7 |  |
| `density_test` | `rddensity` | none | 2 / - | 1e-8 to 1e-6 |  |
| `cem` | `cem` (SSC) | none | 5 / - | 1e-12 |  |
| `balance` | `ttest, unequal`; `pstest`-style weights | none | 4 / - | 1e-12 to 1e-3 | The `balance()` table rounds to 4 decimals, so it is compared at 1e-3; the p-values at 1e-12. |
| `rosenbaum_bounds` | `rbounds` 1.1.6 | none | 1 / - | 1e-6 |  |
| `synth`, `placebo_space`, `placebo_time` | none | `Synth` | - / 5 | 1e-3 to 5e-2 | Donor weights and gap paths are compared with R at 1e-2: the weights solve a non-convex problem, and R and verimetrics stop at slightly different points. |

## Time series

| Estimator | Stata | R | Tests (Stata / R) | Tolerance | Notes |
| --- | --- | --- | --- | --- | --- |
| `adf`, `pp`, `kpss`, `dfgls`, `zivot_andrews` | `dfuller`, `pperron` | `urca` | 5 / 6 | 1e-9 to 2e-5 | `kpss` and `zivot_andrews` are checked against R only; one PP statistic at 2e-5. |
| `arima`, `arma` | `arima` | `stats::arima` | 1 / 1 | 1e-6 to 1e-4 | Log-likelihoods at 1e-6; coefficients at 1e-4 (numerical optimiser). |
| `garch` | `arch` | `rugarch` | 1 / 1 | 6e-3 | Compared at 6e-3: the likelihood is flat near the optimum. |
| `var_fit`, `var_select_order` | `var`, `varsoc` | `vars::VARselect` | 1 / 1 | 1e-6 |  |
| `granger_causality`, `instantaneous_causality` | none | `vars::causality` | - / 2 | 1e-10 to 1e-2 | F statistics and p-values at 1e-4; a check that the Wald and F p-values agree uses 1e-2. |
| `johansen_cointegration` | `vecrank` | `urca::ca.jo` | 8 / 3 | 1e-6 to 1e-4 | R is compared at 1e-4. |
| `vecm_fit`, `vec2var` | none | structure only | - / 1 | exact | No numerical VECM check yet: the R fixture stores no VECM estimates. |
| `ardl_fit`, `uecm_fit`, `bounds_test` | `ardl` 1.0.6 | `ARDL` 0.2.5 | 3 / 1 | 1e-6 |  |

## Not checked yet

- `psm`: no Stata (`teffects psmatch`) or R (`MatchIt`) comparison yet.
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
