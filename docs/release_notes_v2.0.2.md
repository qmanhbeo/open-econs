# verimetrics 2.0.2

Fixes wrong results in `vm.iv` and `vm.gmm`. Upgrade with
`pip install -U verimetrics`.

**If you use `iv` or `gmm`, check the list below and re-run the models it
describes.** The errors are in every earlier release, including 2.0.1 and
`open-econs`, and most gave no warning. `ols`, `fe` and the other estimators are
not affected.

## Which models to re-run

- **Formulas with anything beyond `a + b`.** `iv` and `gmm` fitted a different
  model from the one written:

  | Written | Fitted before |
  |---|---|
  | `y ~ 0 \| ...`, `- 1` | constant kept |
  | `a*b` among the controls | `a + b`, no interaction |
  | `I(a**2)` | `I(a + 2)` |
  | `a - b` | `a + b` |
  | `C(x)` as the endogenous regressor | treated as exogenous |
  | `z1*z2` as instruments, with fixed effects | `z1 + z2` |

- **Weak-instrument checks in `iv` with controls.** Without fixed effects,
  `first_stage_f` also tested the controls, so weak instruments could look
  strong. In one column of Acemoglu, Johnson & Robinson (2001) it gave 31.2
  where the F is 3.5. `cragg_donald_stat` is now the actual Cragg-Donald
  statistic.
- **Overidentification tests in `iv` with fixed effects.** `hansen_j_stat`
  ignored the fixed effects.
- **`iv` with fixed effects and entities observed only once.** Coefficients were
  right, but residuals and fitted values were attached to the wrong rows, and
  N, degrees of freedom and robust or clustered standard errors differed from
  Stata.

## Also new

- With fixed effects, `iv` formulas can now use factors, interactions and
  transformed outcomes (`C(g)`, `a:b`, `np.log(y)`), which used to raise an error.

## How it was checked

Against R (`AER`, `sandwich`, `fixest`) to 1e-6, and against the examples printed
in the Stata manuals ([R] ivregress postestimation, [XT] xtivreg).
301 tests against Stata and R output run in CI (134 Stata, 167 R). The full list
of changes is in the
[CHANGELOG](https://github.com/qmanhbeo/verimetrics/blob/main/CHANGELOG.md).

One known limit: `hansen_j_stat` in `iv` is the Sargan statistic, which assumes
iid errors even when `vcov` is robust or clustered.
