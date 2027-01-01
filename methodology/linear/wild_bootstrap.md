---
method: wild_cluster_bootstrap
aliases:
  - boottest
  - wild cluster restricted bootstrap
  - WCR
category: diagnostics
api:
  - vm.boottest()
context_api: []
panel_api: []
problem: cluster-robust t-tests over-reject when there are few clusters
estimator: wild cluster restricted bootstrap p-value and confidence interval for one coefficient
stata_equivalent:
  - boottest (Roodman et al. 2019)
r_equivalent:
  - fwildclusterboot::boottest
status: experimental
tier: 2
references:
  - roodman2019fast
  - cameron2008bootstrap
  - cameron2015practitioner
---

# Wild Cluster Bootstrap — `vm.boottest`

> **Summary**: a p-value and confidence interval for one coefficient that
> stay reliable with few clusters, matching Stata `boottest` and R
> `fwildclusterboot`.

## Overview

With fewer than about 30 clusters the CRV1 variance is biased down and
cluster-robust t-tests reject too often (Cameron and Miller 2015).  The wild
cluster *restricted* bootstrap (WCR; Cameron, Gelbach and Miller 2008)
imposes the null, flips the sign of each cluster's restricted residuals and
compares the original t statistic with the bootstrap ones.  `vm.boottest`
implements it after `vm.ols` and `vm.fe` with one-way clustering.

## Algorithm

For `H0: beta_j = r`, let `a = X (X'X)^{-1} e_j`, `u~(r)` the residuals of
the restricted fit (linear in `r`: `u~ = M_o y - r M_o x_j`, with `M_o` the
projection off the other regressors), and `c = G/(G-1) (N-1)/(N-K)`.
Following Roodman, MacKinnon, Nielsen and Webb (2019):

* numerator of draw `b`: `sum_g v_bg s_g`, with `s_g = a_g' u~_g`;
* cluster scores of draw `b`: `sum_h v_bh C_gh`, with
  `C = F - A (X'X)^{-1} B'`, `A_g = X_g' a_g`, `B_h = X_h' u~_h` and
  `F_gh = sum_{i in g} a_i [M_D (1_h o u~)]_i`;
* `t*_b = num_b / sqrt(c sum_g score_bg^2)`; the original `t` uses the
  unrestricted residuals.

`M_D` is the fixed-effect projection after `vm.fe`.  Without fixed effects,
or with fixed effects nested in the clusters, `F = diag(s)`.  When the fixed
effects cut across clusters, `M_D (1_h o u~)` spills into other clusters and
`F` must be computed in full: the first version left this out, and the R
fixture with a non-nested fixed effect caught it.

The p-value is the share of draws with `|t*_b| > |t|`, as both reference
packages count.  Under full enumeration the sign vectors `+1` and `-1`
reproduce `|t|` exactly; they are ties and do not count.  The confidence
interval is the set of nulls `r0` with `p(r0) >= 1 - level`; `p(r0)` is a
step function, and each bound is located by bisection to machine precision
using the linearity of `u~` in `r0`.

With Rademacher weights and `2**G <= reps`, all `2**G` sign vectors are
used, so the p-value is exact.  Webb's six-point and Mammen's two-point
weights are available for random draws.

## Parity

* R `fwildclusterboot` 0.14.3 (`tests/r/tests/test_r_wildboot.py`): OLS with
  8 and 12 clusters, a non-zero null, and a fixed effect that is not nested
  in the clusters.  p-values equal exactly, t statistics to 1e-14,
  confidence bounds to 6e-10 once R's root finder runs to `tol = 1e-10`
  (with its default 10 iterations it stops about 2e-5 short).
* `t_stat` uses `fixef.K = "none"` (fixed effects not counted in `K`), as
  `fwildclusterboot`'s default; it can differ from `vm.fe`'s own t
  statistic, which follows fixest's `fixef.K = "nested"`.  The p-value does
  not depend on this factor.
* No Stata `boottest` fixture yet.

## Not yet covered

Weighted regressions, multi-way clustering, joint tests of several
restrictions, the unrestricted variant (WCU), and IV (the WRE bootstrap).
