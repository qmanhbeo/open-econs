#!/usr/bin/env Rscript
# Sun-Abraham with fixest::sunab's reference cohorts, in base R.
# fixest is not needed: sunab() builds cohort x relative-period dummies and
# feols() runs least squares with unit and period effects, so lm() with the
# same dummies and factor effects gives the same coefficients and IID
# covariance. The rules transcribed from fixest R/did.R (sunab) and
# src/misc_funs.cpp (cpp_find_never_always_treated):
#   - a missing cohort: row dropped;
#   - a cohort value that is not a period (never treated, coded 9999): no
#     dummies, row kept as a control;
#   - a cohort whose rows are all at or after treatment (always treated):
#     rows dropped; all before treatment: no dummies, kept;
#   - relative period -1: no dummy (reference).
# aggregate(agg = "att"): the coefficients with relative period >= 0,
# weighted by the number of observations in each cell; SE sqrt(w' V w).
# R-squared and adjusted R-squared as fixest's r2(), from lm()'s summary.
#
# argv[1] = input csv  (tests/r/fixtures/inputs/did_sa_refs_input.csv)
# argv[2] = output json (tests/r/fixtures/expected/did_sa_refs.json)

library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
d <- d[!is.na(d$cohort), ]
periods <- sort(unique(d$t))
ref_cohort <- !(d$cohort %in% periods)
rel <- ifelse(ref_cohort, NA, d$t - d$cohort)
always <- rep(FALSE, nrow(d))
for (c in unique(d$cohort[!ref_cohort])) {
  r <- rel[d$cohort == c]
  if (all(r < 0)) rel[d$cohort == c] <- NA
  if (all(r >= 0)) always[d$cohort == c] <- TRUE
}
d$rel <- rel
d <- d[!always, ]
cells <- with(d[!is.na(d$rel) & d$rel != -1, ], unique(data.frame(rel, cohort)))
cells <- cells[order(cells$rel, cells$cohort), ]
names_cells <- sprintf("time::%d:cohort::%d", cells$rel, cells$cohort)
for (j in seq_len(nrow(cells))) {
  d[[paste0("D", j)]] <- as.numeric(!is.na(d$rel) & d$rel == cells$rel[j] &
                                    d$cohort == cells$cohort[j])
}
dn <- paste0("D", seq_len(nrow(cells)))
fit <- lm(as.formula(paste("y ~ x +", paste(dn, collapse = " + "),
                           "+ factor(id) + factor(t)")), data = d)
b <- coef(fit)[c("x", dn)]
V <- vcov(fit)[c("x", dn), c("x", dn)]
post <- cells$rel >= 0
n_cell <- colSums(d[, dn[post], drop = FALSE])
w <- numeric(length(b)); w[1 + which(post)] <- n_cell / sum(n_cell)
out <- list(
  N = nrow(d),
  names = c("x", names_cells),
  coef = unname(b),
  se = unname(sqrt(diag(V))),
  att = sum(w * b),
  att_se = sqrt(drop(t(w) %*% V %*% w)),
  # fixest r2(est, "r2") and "ar2": 1 - SSR/SST on the estimation sample,
  # and the adjustment with every parameter counted (fixed effects included),
  # which is lm()'s with the effects as dummies.
  r2 = summary(fit)$r.squared,
  adj_r2 = summary(fit)$adj.r.squared
)
write_json(out, args[2], digits = NA, auto_unbox = TRUE, pretty = TRUE)
