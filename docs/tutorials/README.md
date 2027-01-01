# Tutorials

Worked, runnable walkthroughs for verimetrics estimators. Each mirrors the same
structure: generate a small dataset → estimator call → `tidy()` / `summary()` /
key attributes → output interpretation → honest parity note.

| Tutorial | Estimator(s) | Maps to |
|----------|--------------|---------|
| [Quickstart for Stata users](quickstart_stata.md) | `vm.ols`, `vm.etable`, `vm.boottest` | Stata `regress`, `test`, `predict`, `esttab` |
| [Applied Micro Tour](applied_micro_tour.md) ([Colab](https://colab.research.google.com/github/qmanhbeo/verimetrics/blob/main/docs/tutorials/applied_micro_tour.ipynb)) | `vm.ols`, `vm.fe`, `vm.poisson`, `vm.nbreg`, `vm.tobit`, `vm.ologit`, `result.dfbetas` | Stata and R mappings in each section |
| [OLS](ols.md) | `vm.ols` | Stata `reg` / R `lm` |
| [Fixed Effects](fe.md) | `vm.fe` | Stata `xtreg, fe` / R `fixest::feols` |
| [IV](iv.md) | `vm.iv` | Stata `ivregress` / R `AER::ivreg` |
| [DiD](did.md) | `vm.did`, `vm.event_study`, `vm.did_cs`, `vm.did_sa`, `vm.did_gardner` | Stata `did` / R `fixest` / `csdid` / `fixest::sunab` / `did2s` |
| [RDD](rdd.md) | `vm.rdd`, `vm.density_test` | R `rdrobust` / Stata `rddensity` |
| [PSM](psm.md) | `vm.psm`, `vm.cem`, `vm.balance`, `vm.rosenbaum_bounds` | R `MatchIt` / `Matching` / Stata `teffects psmatch` / `rbounds` |
| [Synthetic Control](synth_control.md) | `vm.synth`, `vm.placebo_space`, `vm.placebo_time` | R `Synth` / Stata `synth` |

**Validation bar.** These tutorials are smoke-tested locally for runnability
and sensible numbers. They are *not* a claim of full Stata/R numerical parity;
parity is established by the project's gated fixture tests (see each tutorial's
parity note for the relevant test file). Each tutorial states its known
limitations plainly.
