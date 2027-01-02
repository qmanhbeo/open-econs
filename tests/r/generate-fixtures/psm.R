# psm.R -- Matching::Match (Sekhon) on the same scores: ATT and ATE with ties, with
# 1 and 3 matches.  Match() does not correct its standard error for the scores being
# estimated, so only the estimates are comparable.
args <- commandArgs(trailingOnly = TRUE)
library(Matching)
library(jsonlite)

df <- read.csv(args[1])
df$g <- round(df$x1)          # discrete covariates, hence many tied scores
df$k <- as.integer(df$x2 > 0)
run <- function(f, estimand, m) {
  ps <- fitted(glm(f, binomial, df, control = glm.control(epsilon = 1e-14)))
  r <- Match(Y = df$y, Tr = df$t, X = ps, estimand = estimand, M = m, Weight = 1,
             ties = TRUE, distance.tolerance = 1e-20)
  as.numeric(r$est)
}
models <- list(continuous = t ~ x1 + x2, tied = t ~ g + k)
out <- lapply(models, function(f) list(
  att_1 = run(f, "ATT", 1), att_3 = run(f, "ATT", 3),
  ate_1 = run(f, "ATE", 1), ate_3 = run(f, "ATE", 3)))
write_json(out, args[2], auto_unbox = TRUE, digits = 15, pretty = TRUE)
