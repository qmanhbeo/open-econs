#!/usr/bin/env Rscript
# nbreg_pooled.R - pooled NB2 on a realistically sized sample (4,400 rows,
# seven regressors, mean count about 5), R MASS::glm.nb as ground truth.
#
# At this size the joint BFGS fit in vm.nbreg stops with "precision loss" at the
# optimum; earlier versions then replaced its point by an unconverged
# Nelder-Mead run and returned a fit far from the MLE (see
# methodology/limited/nbreg.md).
#
# argv[1] = input csv, argv[2] = output json.
# Records: coef and se (summary.glm, i.e. the GLM bread with theta fixed),
# theta and loglik.

library(MASS)
library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
m <- glm.nb(y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7, data = df,
            control = glm.control(epsilon = 1e-12, maxit = 100))
s <- summary(m)$coefficients
out <- list(
  terms = rownames(s),
  coef = unname(s[, "Estimate"]),
  se = unname(s[, "Std. Error"]),
  theta = m$theta,
  loglik = as.numeric(logLik(m))
)
write_json(out, args[2], digits = 15, auto_unbox = TRUE, pretty = TRUE)
