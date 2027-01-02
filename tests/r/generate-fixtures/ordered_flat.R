#!/usr/bin/env Rscript
# Ordered logit / probit where the likelihood is flat: regressors in the tens,
# cutpoints far from zero. Ground truth = ordinal::clm converged to gradTol
# 1e-12, model-based covariance, in verimetrics' order (slopes, then cutpoints;
# clm's theta_j is Stata's cut_j).
#
# argv[1] = input csv  (tests/r/fixtures/inputs/ordered_flat_input.csv)
# argv[2] = output json (tests/r/fixtures/expected/ordered_flat.json)

library(ordinal)
library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
df$yo <- factor(df$yo, levels = sort(unique(df$yo)), ordered = TRUE)

one <- function(link) {
  fit <- clm(yo ~ age + inc + ed, data = df, link = link,
             control = clm.control(gradTol = 1e-12, relTol = 1e-14, maxIter = 1000))
  ord <- c(names(fit$beta), names(fit$alpha))
  list(coef = unname(c(fit$beta, fit$alpha)),
       se = unname(sqrt(diag(vcov(fit)[ord, ord]))),
       loglik = as.numeric(logLik(fit)))
}

out <- list(logit = one("logit"), probit = one("probit"))
write_json(out, args[2], digits = NA, auto_unbox = TRUE, pretty = TRUE)
