# Tutorials

Worked, runnable walkthroughs for open-econs estimators. Each mirrors the same
structure: generate a small dataset → estimator call → `tidy()` / `summary()` /
key attributes → output interpretation → honest parity note.

| Tutorial | Estimator(s) | Maps to |
|----------|--------------|---------|
| [Applied Micro Tour](applied_micro_tour.md) ([Colab](https://colab.research.google.com/github/qmanhbeo/open-econs/blob/main/docs/tutorials/applied_micro_tour.ipynb)) | `oe.ols`, `oe.fe`, `oe.poisson`, `oe.nbreg`, `oe.tobit`, `oe.ologit`, `result.dfbetas` | Stata and R mappings in each section |
| [OLS](ols.md) | `oe.ols` | Stata `reg` / R `lm` |
| [Fixed Effects](fe.md) | `oe.fe` | Stata `xtreg, fe` / R `fixest::feols` |
| [IV](iv.md) | `oe.iv` | Stata `ivregress` / R `AER::ivreg` |
| [DiD](did.md) | `oe.did`, `oe.event_study`, `oe.did_cs`, `oe.did_sa`, `oe.did_gardner` | Stata `did` / R `fixest` / `csdid` / `fixest::sunab` / `did2s` |
| [RDD](rdd.md) | `oe.rdd`, `oe.density_test` | R `rdrobust` / Stata `rddensity` |
| [PSM](psm.md) | `oe.psm`, `oe.cem`, `oe.balance`, `oe.rosenbaum_bounds` | R `MatchIt` / `Matching` / Stata `teffects psmatch` / `rbounds` |
| [Synthetic Control](synth_control.md) | `oe.synth`, `oe.placebo_space`, `oe.placebo_time` | R `Synth` / Stata `synth` |

**Validation bar.** These tutorials are smoke-tested locally for runnability
and sensible numbers. They are *not* a claim of full Stata/R numerical parity;
parity is established by the project's gated fixture tests (see each tutorial's
parity note for the relevant test file). Each tutorial states its known
limitations plainly.
