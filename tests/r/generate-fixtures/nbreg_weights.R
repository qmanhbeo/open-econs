#!/usr/bin/env Rscript
# nbreg_weights.R - pooled NB2 with observation weights, R as ground truth.
#   MASS::glm.nb(weights = w): coef, theta, loglik and summary() SEs (GLM
#   information with theta fixed, each observation weighted);
#   sandwich::sandwich(): the HC0 sandwich with weighted scores.
#
# argv[1] = input csv, argv[2] = output json.

library(MASS)
library(sandwich)
library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
m <- glm.nb(y ~ x1 + x2 + x4, data = df, weights = w,
            control = glm.control(epsilon = 1e-12, maxit = 100))
out <- list(
  terms = names(coef(m)),
  coef = unname(coef(m)),
  se = unname(summary(m)$coefficients[, "Std. Error"]),
  se_hc0 = unname(sqrt(diag(sandwich(m)))),
  theta = m$theta,
  loglik = as.numeric(logLik(m))
)
write_json(out, args[2], digits = 15, auto_unbox = TRUE, pretty = TRUE)
