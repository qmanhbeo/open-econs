# Regression Discontinuity (`rdd`) — built-in estimator and bandwidth

`vm.rdd()` has two paths. With the `rdrobust` package installed and the default
`bandwidth_select="cct"`, the estimate comes straight from `rdrobust`. Otherwise
(no `rdrobust`, as on CI, or `bandwidth_select="ik"`) a built-in local linear
estimator runs. This note records what the built-in path must reproduce and the
bugs that replications exposed.

Reference: R/Stata `rdrobust` (rdpackages/rdrobust, commit b879aeb, files
`R/rdrobust/R/functions.R` and `stata/rdrobust_functions.do`). Parity fixture:
`tests/r/generate-fixtures/rdd_builtin.R`, a base-R transcription of the
conventional estimate and standard error at a given bandwidth, checked against
the authors' Python `rdrobust` 2.1.4 to machine precision.

## Nearest-neighbour residuals (`vcov="nn"`)

`rdrobust_res(vce="nn")` finds at least 3 neighbours for each observation on its
own side of the cutoff:

- **Ties.** The observation's own tied values are always neighbours, and a tied
  block on either side enters as a whole (`dups` / `dupsid`), so an observation
  can have more than 3 neighbours.
- **Equal distances.** Left and right distances count as equal when they differ
  by at most `max(d_left, d_right) * sqrt(eps)`; then both sides enter. On a
  decimal grid (0.01, 0.02, ...) floating-point differences would otherwise
  break ties arbitrarily.

**Bug found (Lee 2008 replication).** The built-in residuals ignored ties and
compared distances exactly. On Lee's House data at h = 0.2649 (107 tied values
in the window) the standard error was 0.008103 instead of rdrobust's 0.008303;
Imbens and Kalyanaraman print 0.0083. Any running variable with repeated values
(vote shares, test scores, ages, dates) was affected. Fixed; test
`tests/non_stata_nor_r/test_rdd_r_reference.py`.

## Sample: positive kernel weight only

rdrobust keeps, on each side, the observations with `w = 1 - |x - c| / h > 0`.
A point at exactly `|x - c| = h` has zero weight: it does not move the fit, but
the built-in path kept it (`|x - c| <= h`), so it was counted in
`n_left`/`n_right` and could serve as a nearest neighbour, which changed the NN
standard error. Only running variables with values exactly on the bandwidth
edge were affected (common on a grid with a round bandwidth). Fixed; test
`test_rdd_builtin_drops_points_on_the_bandwidth_edge`.

## Fuzzy standard error

rdrobust's fuzzy estimate is `tau = tau_Y / tau_T` with the delta-method
variance

    V = V_Y / tau_T^2 - 2 tau_Y C_YT / tau_T^3 + tau_Y^2 V_T / tau_T^4

where `C_YT` is the covariance of the reduced-form and first-stage intercept
differences, summed over the two sides (each side contributes
`sum(psi_Y * psi_T)` with `psi = e1' (X'WX)^-1 x w r`).

**Bug found.** The built-in path left out `C_YT`. Outcome and treatment usually
move together, so the standard error came out too large: on simulated data (4,000 points, half the units compliers)
0.257 instead of rdrobust's 0.170 at h = 0.4. The old Stata fuzzy fixture (`rdd_fuzzy`)
did not catch it because its treatment is a deterministic function of the side
of the cutoff (first stage exactly 1, `V_T = 0`). Fixed; test
`test_rdd_builtin_fuzzy_se_includes_covariance`.

## Imbens-Kalyanaraman bandwidth (`bandwidth_select="ik"`)

Implemented as in Imbens and Kalyanaraman, cemmap working paper CWP05/10
(2010), Section 4.2 (the algorithm is spelled out in `_ik_bandwidth`). On Lee's
(2008) House data it reproduces every intermediate value the paper prints:
h1 = 0.1445, N = 836/862, f(0) = 0.8962, s = 0.1047/0.1202, m3 = -1.0119,
h2 = 0.6057/0.6105, m2 = 0.0455/-0.8471, r = 0.0275/0.0225 and
h_opt = 0.3005 (0.3042 without regularization).

Other published versions differ, so say which one you compare with:

| Version | Variance | Cubic fitted on | Regularization | Lee h_opt |
|---|---|---|---|---|
| NBER WP 14726 (2009), R `rdd::IKbandwidth` | pooled | between side medians | 720 | 0.2649 |
| cemmap CWP05/10 (2010), **verimetrics** | per side | whole sample | 720 | 0.3005 |
| R `rddtools::rdd_bw_ik` (cites RES 2012 eq. 16) | per side | whole sample | 2160 | 0.2939 |

We could not read the journal version (Review of Economic Studies 79, 2012);
if its constant is 2160, a `regularization=` option is the way to offer both
(AGENTS rule 15).

**Bug found (Lee 2008 replication).** The old selector was not IK: one pooled
variance from a local linear fit with h = 1, a Silverman-type density with a
triangular kernel, second derivatives from global cubics, `m2_+^2 + m2_-^2` in
place of `(m2_+ - m2_-)^2`, no regularization and a clamp to 1%-50% of the
range. It gave 0.1912 on Lee's data. Fixed; test `test_rdd_ik_bandwidth_matches_r`
(fixture `rdd_ik.R`, the steps in base R).

## Missing values

rdrobust drops observations with a missing outcome, running variable or (fuzzy)
treatment. `rdd()` now does the same on both paths and says so with a
`RowsDroppedWarning`. **Bug found:** the built-in path kept them, so a single
missing outcome inside the bandwidth made the estimate NaN (and a missing
running variable silently fell out of the window only by accident of NaN
comparisons). Test `test_rdd_drops_rows_with_missing_values`.

## `density_test`: missing running values

The `rddensity` backend drops missing values of the running variable. The
built-in backend (used when `rddensity` is not installed) counted them on the
right of the cutoff (`x >= c` is False for NaN, but the count was `n - n_left`)
and the estimate moved: on Lee's data with one missing margin, theta was
0.184450 instead of 0.184478. Both backends now drop missing values with a
`RowsDroppedWarning`. Test `test_density_builtin_drops_missing_running_values`.
