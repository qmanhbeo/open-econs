# verimetrics 2.2.0

Fixes three sources of wrong numbers, adds the effect on the treated to `vm.psm` and
weights to fixed-effects models, and replicates *Democracy Does Cause Growth*.
Upgrade with `pip install -U verimetrics`.

## Re-run models with squared terms on Stata data

If you loaded data with `pd.read_stata` and used a term such as `I(age**2)`, the
results may be wrong in every earlier release, without an error. Stata files store
small whole numbers in 8 bits, and their squares overflowed. This affected any
estimator that takes such terms. Data from CSV files was not affected.

## Re-run your `psm` models

- **Tied scores.** When several observations were equally near, `psm` used just one
  of them. It now averages them all, as Stata does. With discrete covariates (age
  in years, married or not) the change can be large. Without ties, nothing changes.
- **`common_support=True`** gave a wrong standard error.
- **`.balance()` and `.weights`** of the ATE described the effect on the treated.

`psm` now gives every printed digit of nine published Stata results.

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

- **`vm.psm(..., estimand="att")`**: the average effect on the treated, as Stata's
  `atet`. Also `formula=` for the score and `n_neighbors=` for more matches.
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

395 tests against Stata and R output run in CI (157 Stata, 238 R). The full list of
changes is in the [CHANGELOG](https://github.com/qmanhbeo/verimetrics/blob/main/CHANGELOG.md).
