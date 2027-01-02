# ols_weights.R -- lm() with and without weights and an intercept: fit
# statistics, and every covariance from sandwich.
#   HC0, HC2, HC3 have no N/(N-K) factor; HC1 has it.
#   two-way clustering: plain sandwich, no small-sample factor, as ols().
args <- commandArgs(trailingOnly = TRUE)
library(sandwich)
library(jsonlite)

df <- na.omit(read.csv(args[1]))
df$wt <- exp(df$v)
df$g <- factor(df$g)
df$t <- seq_len(nrow(df))
df$cl <- df$t %% 23

fit <- function(m) {
  s <- summary(m)
  se <- function(v) I(unname(sqrt(diag(v))))
  list(
    coef = I(unname(coef(m))), r2 = s$r.squared, adj_r2 = s$adj.r.squared,
    f = unname(s$fstatistic[1]), llf = as.numeric(logLik(m)),
    residuals = unname(m$residuals),
    se = list(
      iid = I(unname(s$coefficients[, 2])),
      hc0 = se(vcovHC(m, "HC0")), hc1 = se(vcovHC(m, "HC1")),
      hc2 = se(vcovHC(m, "HC2")), hc3 = se(vcovHC(m, "HC3")),
      cluster = se(vcovCL(m, df$id, type = "HC1")),
      twoway = se(vcovCL(m, df[c("id", "cl")], type = "HC0", cadjust = FALSE)),
      hac = se(NeweyWest(m, lag = 2, prewhite = FALSE, adjust = FALSE))
    )
  )
}

write_json(list(
  plain = fit(lm(y ~ w + x, df)),
  weighted = fit(lm(y ~ w + x, df, weights = wt)),
  no_constant = fit(lm(y ~ 0 + w + x, df)),
  one_regressor = fit(lm(y ~ 0 + x, df)),
  all_dummies = fit(lm(y ~ 0 + g + x, df)),
  no_constant_weighted = fit(lm(y ~ 0 + w + x, df, weights = wt))
), args[2], auto_unbox = TRUE, digits = 15, pretty = TRUE)
