#!/usr/bin/env Rscript
# wildboot.R - R parity anchor for vm.boottest() using fwildclusterboot.
#
# Wild cluster restricted (WCR) bootstrap with Rademacher weights.  The
# number of clusters is small enough (8 and 12) that B = 9999 exceeds 2^G,
# so fwildclusterboot enumerates every sign vector and the p-values are
# deterministic: no random numbers need to match.  The confidence-interval
# root finder runs to tol = 1e-10 (its default, 1e-6 with 10 iterations,
# stops about 2e-5 short of the exact interval bound).
#
# Args: argv[1] = input csv, argv[2] = output json

suppressPackageStartupMessages({
  library(fwildclusterboot)
  library(fixest)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])

run <- function(fit, param, clustid, r = 0) {
  b <- boottest(fit, param = param, clustid = clustid, B = 9999, r = r,
                type = "rademacher", impose_null = TRUE,
                p_val_type = "two-tailed", conf_int = TRUE, engine = "R",
                tol = 1e-10, maxiter = 1000)
  list(p_val = unname(b$p_val), t_stat = unname(b$t_stat), B = unname(b$B),
       conf_int = unname(as.numeric(b$conf_int)), N_G = unname(b$N_G))
}

ols <- lm(y ~ x1 + x2, data = df)
ols_fx <- feols(y ~ x1 + x2, data = df)
fe_fx <- feols(y ~ x1 + x2 | fe, data = df)

out <- list(
  r_version = R.version.string,
  fwildclusterboot = as.character(packageVersion("fwildclusterboot")),
  ols_g8_x1 = run(ols, "x1", ~g8),
  ols_g8_x2 = run(ols, "x2", ~g8),
  ols_g8_x1_r = run(ols, "x1", ~g8, r = 0.5),
  ols_g12_x1 = run(ols, "x1", ~g12),
  feols_g8_x1 = run(ols_fx, "x1", ~g8),
  fe_g8_x1 = run(fe_fx, "x1", ~g8)
)
write(toJSON(out, auto_unbox = TRUE, digits = NA), args[2])
