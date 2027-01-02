#!/usr/bin/env Rscript
# Full covariance matrix of ordered logit / probit, cutpoints included.
# Ground truth = ordinal::clm (Christensen 2019), model-based (OIM) covariance,
# fitted to tight convergence (gradTol 1e-10).
#
# argv[1] = input csv  (tests/r/fixtures/inputs/ordered_input.csv)
# argv[2] = output json (tests/r/fixtures/expected/ordered_vcov.json)
#
# clm orders its parameters thresholds first, then slopes, and uses
# P(Y <= j) = F(theta_j - x'b): theta_j is the same number as Stata's cut_j.
# The JSON reorders to verimetrics' order (slopes, then cut1..cutJ-1).

library(ordinal)
library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
df$y <- factor(df$y, levels = sort(unique(df$y)), ordered = TRUE)

one <- function(link) {
  fit <- clm(y ~ x1 + x2 + x3, data = df, link = link,
             control = clm.control(gradTol = 1e-10, relTol = 1e-12, maxIter = 1000))
  V <- vcov(fit)
  k <- length(fit$alpha)
  ord <- c(names(fit$beta), names(fit$alpha))
  V <- V[ord, ord]
  list(coef = unname(c(fit$beta, fit$alpha)),
       vcov = unname(V),
       loglik = as.numeric(logLik(fit)),
       n_cut = k)
}

out <- list(logit = one("logit"), probit = one("probit"))
write_json(out, args[2], digits = NA, auto_unbox = TRUE, pretty = TRUE)
