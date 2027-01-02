# verimetrics 2.0.1

A bug-fix release. Upgrade with `pip install -U verimetrics`.

## Fixed

- **`fe` crashed on panels with an entity observed only once.** Any such
  "singleton" group made `vm.fe` fail with "Length of values does not match
  length of index". `fe` now keeps singleton groups, as Stata `xtreg` and R
  `fixest::feols` do. The slopes are unchanged, and the number of
  observations, groups and clustered standard errors follow Stata. The bug
  turned up while reproducing the [XT] xtreg example from the Stata manual,
  which verimetrics now matches to every printed digit.

## New

- **[Parity page](https://github.com/qmanhbeo/verimetrics/blob/main/docs/parity.md):**
  every comparison with Stata and R, with the command it is checked against,
  the number of tests, the tolerances and how each Stata check was made. It
  is generated from the tests, so it cannot drift from them. It also lists
  what is not checked yet.
- **[Quickstart for Stata users](https://github.com/qmanhbeo/verimetrics/blob/main/docs/tutorials/quickstart_stata.md):**
  a first regression in five minutes, with the Stata command beside each
  call.
- **More Stata checks:** collinear regressors against Stata's own output
  for the reduced model, and the printed [XT] xtreg manual example (with
  `grade` and race omitted), conventional and robust.

## Reference checks

223 tests against Stata and R output run in CI (131 Stata, 92 R). The full
list of changes is in the [CHANGELOG](https://github.com/qmanhbeo/verimetrics/blob/main/CHANGELOG.md).
