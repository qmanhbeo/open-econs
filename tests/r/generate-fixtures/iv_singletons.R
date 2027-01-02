# iv_singletons.R -- fixed-effects IV when some entities are observed once.
# fixest 0.14 drops singleton groups by default; fixef.rm = "none" keeps them,
# as Stata xtivreg does.
args <- commandArgs(trailingOnly = TRUE)
library(fixest)
library(jsonlite)

df <- read.csv(args[1])
fit <- feols(y ~ w | id | x ~ z1 + z2, data = df, fixef.rm = "none")
terms <- c("w", "fit_x")
se_of <- function(v) unname(se(summary(fit, vcov = v))[terms])

sargan <- function(m) {
  s <- fitstat(m, "sargan", simplify = TRUE)
  c(s$stat, s$p)
}

write_json(list(
  nobs = nobs(fit),
  coef = unname(coef(fit)[terms]),
  se_iid = se_of("iid"),
  se_hetero = se_of("hetero"),
  se_cluster = se_of(~id),
  residuals = unname(resid(fit)),
  sargan = sargan(fit),
  sargan_twoway = sargan(feols(y ~ w | id + t | x ~ z1 + z2, data = df, fixef.rm = "none")),
  first_stage_f = fitstat(fit, "ivf", simplify = TRUE)$stat
), args[2], auto_unbox = TRUE, digits = 15, pretty = TRUE)
