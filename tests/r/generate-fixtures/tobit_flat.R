#!/usr/bin/env Rscript
# Tobit where the likelihood is flat along the intercept: large regressors,
# three quarters of the sample censored (shaped like Fair's affairs data).
# Ground truth = AER::tobit (survival::survreg), converged to rel.tolerance
# 1e-14. Model-based (OIM) covariance. Log(scale) and its variance are
# reported as survreg gives them.
#
# argv[1] = input csv  (tests/r/fixtures/inputs/tobit_flat_input.csv)
# argv[2] = output json (tests/r/fixtures/expected/tobit_flat.json)

suppressMessages(library(AER))
library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
ctl <- survreg.control(rel.tolerance = 1e-14, maxiter = 200)
fml <- y ~ age + ym + rel + occ + rat

one <- function(fit) {
  list(coef = unname(coef(fit)),
       se = unname(sqrt(diag(vcov(fit)))[seq_along(coef(fit))]),
       log_scale = log(fit$scale),
       loglik = as.numeric(logLik(fit)))
}

# tobit() evaluates left/right inside the model frame, so pass literals.
out <- list(left = one(tobit(fml, left = 0, right = Inf, data = df, control = ctl)),
            both = one(tobit(fml, left = 0, right = 12, data = df, control = ctl)))
write_json(out, args[2], digits = NA, auto_unbox = TRUE, pretty = TRUE)
