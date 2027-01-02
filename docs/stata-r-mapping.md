# verimetrics ↔ Stata / R Command Mapping

**If you know the Stata or R command, you already know the verimetrics
equivalent.** This is the full mapping companion to the README's short list.
Every verimetrics estimator is validated against the corresponding Stata / R
implementation to ≤1e-6 (machine precision for IV / Arellano-Bond / synthetic
control).

## Stata → verimetrics

| Stata                | verimetrics                  |
| -------------------- | --------------------------- |
| `regress`            | `vm.ols()`                  |
| `xtreg, fe`          | `vm.fe()`                   |
| `ivregress 2sls`     | `vm.iv()`                   |
| `logit` / `probit`   | `vm.logit()` / `vm.probit()`|
| `mlogit`             | `vm.mlogit()` (multinomial logit) |
| `oaxaca`             | `vm.oaxaca()`               |
| `xtabond2`           | `vm.abond()`                |
| `gmm`                | `vm.gmm()`                  |
| `csdid`              | `vm.did_cs()`               |
| `eventstudyinteract`| `vm.did_sa()` / `vm.event_study()` |
| `did2s`              | `vm.did_gardner()`          |
| `rdrobust`           | `vm.rdd()`                  |
| `rddensity`          | `vm.density_test()`         |
| `teffects psmatch`   | `vm.psm()`                  |
| `teffects psmatch, atet` | `vm.psm(estimand="att")` |
| `teffects psmatch` (cem) | `vm.cem()`               |
| `synth_runner`       | `vm.synth()` / `vm.placebo_space()` / `vm.placebo_time()` |
| `dfuller` / `pperron` / `vars` / `var` | `vm.adf()` / `vm.pp()` / `vm.var()` / `vm.arima()` |
| `arch`               | `vm.garch()`                |
| `ardl`               | `vm.ardl_fit()` / `vm.uecm_fit()` |
| `ardl` (bounds) / `ardlbounds` | `vm.uecm_fit(...).bounds_test()` |

## R → verimetrics

| R                    | verimetrics                  |
| -------------------- | --------------------------- |
| `fixest` / `plm`     | `vm.fe()` / `vm.PanelContext()` |
| `AER::ivreg`         | `vm.iv()`                   |
| `did`                | `vm.did_cs()`               |
| `fixest::sunab`      | `vm.did_sa()`               |
| `fixest::did2s`      | `vm.did_gardner()`          |
| `synth`              | `vm.synth()`                |
| `MatchIt`            | `vm.psm()`                  |
| `cobalt`             | `vm.balance()`             |
| `rbounds`            | `vm.rosenbaum_bounds()`    |
| `urca` / `vars`      | `vm.adf()` / `vm.var()`    |
| `ARDL` / `dynamac`   | `vm.ardl_fit()` / `vm.uecm_fit()` / `.bounds_test()` |

## Full method catalog

See [README](../README.md#supported-methods) for the complete
`Supported Methods` table (every estimator, with status). Step-by-step porting
walkthroughs live in [Tutorials](tutorials/README.md).

## See also

- [Migrating from Stata](migrating_from_stata.md) / [Migrating from R](migrating_from_r.md)
- [Methodology](../methodology/) — per-estimator specification and Stata/R equivalents.
