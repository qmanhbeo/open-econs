# verimetrics 2.2.0

Repairs `vm.abond` (Arellano-Bond GMM), adds weights to fixed-effects models, and
replicates *Democracy Does Cause Growth*. Upgrade with `pip install -U verimetrics`.

## Re-run your `abond` models

Results of `vm.abond` change, for two reasons.

**A better default.** The instruments now start at the second lag of `y`, as in
Arellano and Bond (1991). They used to start one lag later, which left out the
strongest instrument: in simulated panels the estimates of the lag coefficient were
three times as spread out. With one lag, `gmm_lags={"y": (3, None)}` gives the old
instruments.

**Fixes.** These gave wrong numbers in every earlier release, without an error:

- **Panels with gaps.** After a missing year, the value from two years earlier was
  used as last year's.
- **Missing values.** One missing variable removed the whole row, so the others were
  lost as lags and instruments.
- **Time dummies.** They could give meaningless coefficients, around 1e11.
- **Hansen test.** The degrees of freedom could count instruments that were always
  zero.
- **`system=True`.** Wrong Hansen and Sargan p-values, classical one-step standard
  errors about 2% too small, and `n_obs` always 120. Designs that were never checked
  against Stata, such as unbalanced panels, now raise an error.

`abond(collapse=False)` also no longer crashes on unbalanced panels.

## New

- **`vm.fe(..., weights=)`**, and `vm.iv(..., weights=)` together with fixed effects,
  as R `feols(weights=)`.
- **`vm.abond`**: `gmm_lags=` chooses the instrument lags of each variable,
  `small=False` gives `xtabond2`'s default errors, `exogenous=["C(year)"]` covers a
  whole set of dummies, and the result has `.vcov()`.
- **[Replication](https://github.com/qmanhbeo/verimetrics/blob/main/replication/README.md)** of Acemoglu, Naidu, Restrepo and Robinson (2019),
  *Democracy Does Cause Growth*: all 130 numbers in columns 1 to 8 of Table 2 match.

## Also fixed

- `vcov="HC0"` with fixed effects: `fe` stopped with an error and `iv` returned other
  standard errors. Both now match fixest.

375 tests against Stata and R output run in CI (145 Stata, 230 R). The full list of
changes is in the [CHANGELOG](https://github.com/qmanhbeo/verimetrics/blob/main/CHANGELOG.md).
