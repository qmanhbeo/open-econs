# iv_weights.R -- weighted 2SLS: AER::ivreg(weights = w), and the first stage as
# lm(weights = w).  Robust and clustered covariances are written out, so they do
# not depend on how sandwich treats weights in ivreg objects:
#   (Xh'W Xh)^-1  sum(w^2 e^2 xh xh')  (Xh'W Xh)^-1,  N/(N-K) or G/(G-1)*(N-1)/(N-K)
args <- commandArgs(trailingOnly = TRUE)
library(AER)
library(sandwich)
library(jsonlite)

df <- na.omit(read.csv(args[1]))
df$wt <- exp(df$v)
fit <- ivreg(y ~ w + x | w + z1 + z2, data = df, weights = wt)
Xh <- cbind(1, df$w, fitted(lm(x ~ w + z1 + z2, data = df, weights = wt)))
e <- residuals(fit)
score <- df$wt * e * Xh
bread <- solve(crossprod(Xh, df$wt * Xh))
n <- nrow(df)
g <- length(unique(df$id))
se <- function(meat) sqrt(diag(bread %*% meat %*% bread))
full <- lm(x ~ w + z1 + z2, data = df, weights = wt)
f <- function(v) waldtest(lm(x ~ w, data = df, weights = wt), full, vcov = v)$F[2]

write_json(list(
  nobs = n,
  coef = unname(coef(fit)),
  se_iid = unname(coef(summary(fit))[, 2]),
  se_hc1 = se(crossprod(score) * n / (n - 3)),
  se_cluster = se(crossprod(rowsum(score, df$id)) * g / (g - 1) * (n - 1) / (n - 3)),
  residuals = unname(e),
  first_stage_f_iid = f(NULL),
  first_stage_f_hc1 = f(function(m) vcovHC(m, type = "HC1"))
), args[2], auto_unbox = TRUE, digits = 15, pretty = TRUE)
