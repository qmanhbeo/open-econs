#!/usr/bin/env Rscript
# poisson_weights.R - Poisson with one set of fixed effects and observation
# weights, R as ground truth:
#   glm(family = poisson, weights = w) with the fixed effects as dummies:
#   slopes, model-based SEs (summary) and the HC0 sandwich (sandwich::sandwich),
#   whose scores carry the weights;
#   the same without weights (coef_unweighted, se_hc0_unweighted).
#
# argv[1] = input csv, argv[2] = output json.

library(sandwich)
library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
df$g <- factor(df$g)
m <- glm(y ~ x1 + x2 + x4 + g, family = poisson, data = df, weights = w,
         control = glm.control(epsilon = 1e-14, maxit = 100))
keep <- c("x1", "x2", "x4")
out <- list(
  terms = keep,
  coef = unname(coef(m)[keep]),
  se = unname(summary(m)$coefficients[keep, "Std. Error"]),
  se_hc0 = unname(sqrt(diag(sandwich(m)))[keep]),
  n = nrow(df)
)
m0 <- glm(y ~ x1 + x2 + x4 + g, family = poisson, data = df,
          control = glm.control(epsilon = 1e-14, maxit = 100))
out$coef_unweighted <- unname(coef(m0)[keep])
out$se_hc0_unweighted <- unname(sqrt(diag(sandwich(m0)))[keep])
write_json(out, args[2], digits = 15, auto_unbox = TRUE, pretty = TRUE)
