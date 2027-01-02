---
method: psm
aliases:
  - propensity score matching
  - PSM
  - nearest-neighbor matching on the score
category: causal_inference
api:
  - vm.psm()
context_api: []
problem:
  - causal inference with selection on observables
estimator: nearest-neighbor matching on a logit propensity score, with replacement and ties; Abadie-Imbens variance
stata_equivalent:
  - teffects psmatch
r_equivalent:
  - Matching::Match
status: mature
tier: 2
references:
  - abadie_imbens2006
  - abadie_imbens2016
---

# Propensity-score matching — Stata `teffects psmatch` parity

## Estimator

The score `p` is a logit of the treatment on the covariates. The matches of an
observation are the `n_neighbors` (m) nearest in the other group **and every
observation tied with the last of them**. Its counterfactual outcome is their mean.

- ATE: the mean of `d_i = (2t_i - 1)(y_i - matched mean)` over everyone.
- ATT: the mean over the treated, who are the only ones matched.

## Ties (root cause of the error fixed after 2.2.0)

Until then one partner was taken whatever the number of ties. The Stata fixture has
continuous covariates, so no test could see it. With `medu` as the only covariate of
cattaneo2, one observation has up to 1,638 equally near matches: `psm` gave -529,
Stata gives -244.0297. **Any new matching test needs discrete covariates.**

Scores within `TIE = 1e-12` are tied. This only absorbs rounding. Published Stata
output agrees for every tolerance up to 1e-9 and disagrees from 3e-9 on, so Stata's
`dtolerance()` default of `sqrt(epsilon)` for covariate distances does not apply to
scores.

On one dimension a set of matches is a contiguous range of the other group sorted by
score, so all sums over matches are differences of cumulative sums.

## Variance

Notation: N observations in the average; `K_i` the times i is used as a match (a
share `1/n` when it is one of n), `K'_i` the same with `1/n^2`; `xi2_i` the variance
of y among the `nn` nearest in i's own group, itself included; `V` the covariance of
the logit coefficients; `z` the covariates with a constant; `f = p(1-p)`.

ATE:

    [ sum (d_i - tau)^2 + xi2_i (K_i^2 + 2 K_i - K'_i) ] / N^2  -  c' V c
    c = mean of f [ cov(z, y1)/p + cov(z, y0)/(1-p) ]

ATT:

    [ sum_treated (d_i - tau)^2 + sum_controls xi2_i (K_i^2 - K'_i) ] / N1^2
      - c' V c + g' V g
    c = (1/N1) sum f [ z (m1 - m0 - tau) + cov(z, y1) + p/(1-p) cov(z, y0) ]
    g = (1/N1) sum z f [ (2t-1)(y - y_z) - tau ]

`cov(z, ya)` is the local covariance among the `nn` nearest of group a. `ma` is the
mean outcome among the `nn` nearest of group a **other than i itself**. `y_z` is the
mean outcome of the m nearest in the other group by *covariates*.

Two details that the manual leaves open, settled with Stata's published ATET example
(-224.5927, s.e. 30.55147):

| distance for `y_z` | own observation in `ma` | standard error |
|---|---|---|
| **Euclidean** | **excluded** | **30.55147** |
| Euclidean | included | 30.54015 |
| inverse variance | excluded | 30.54833 |
| Mahalanobis | excluded | 30.50894 |

In 400 simulated samples (n = 600) the ATT interval covered the truth 94.5% of the
time, and the mean standard error (0.1313) equalled the spread of the estimates
(0.1311).

## Differences from Stata

- An observation without a match within `caliper` leaves the average; Stata stops.
  The caliper applies to matches, not to the neighbourhoods of the variance.
- Scores within 1e-5 of 0 or 1 give a warning; Stata stops.
- With `common_support=True` the logit is not refitted on the trimmed sample.

## Evidence

- `tests/stata/tests/test_stata_psm.py`: a live Stata run without ties, and nine
  published results with ties, to every printed digit.
- `tests/r/tests/test_r_psm.py`: R `Matching::Match`, eight estimates.
- `tests/non_stata_nor_r/test_psm.py`: both variances against loops written from the
  formulas above.
