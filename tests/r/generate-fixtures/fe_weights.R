# fe_weights.R -- fixest::feols with weights, and HC0, with absorbed fixed effects.
# The Sargan statistic comes from AER::ivreg on dummies: fixest 0.14.2 returns a
# negative one with weights.  ssc(K.adj = FALSE) is HC0.
args <- commandArgs(trailingOnly = TRUE)
library(fixest)
library(jsonlite)

df <- na.omit(read.csv(args[1]))
df$wt <- exp(df$v)
df$per <- rep_len(1:5, nrow(df))
se <- function(m, v, ...) as.numeric(fixest::se(m, vcov = v, ...))
describe <- function(m) list(
  coef = as.numeric(coef(m)), se_iid = se(m, "iid"), se_hc1 = se(m, "hetero"),
  se_hc0 = se(m, "hetero", ssc = ssc(K.adj = FALSE)), se_cluster = se(m, ~id),
  residuals = as.numeric(resid(m)))
fit <- feols(y ~ x + w | id + per, df, weights = ~wt, fixef.rm = "none")
one <- feols(y ~ x + w | id, df, weights = ~wt, fixef.rm = "none")
plain <- feols(y ~ x + w | id + per, df, fixef.rm = "none")
ivw <- feols(y ~ w | id | x ~ z1 + z2, df, weights = ~wt, fixef.rm = "none")
iv0 <- feols(y ~ w | id | x ~ z1 + z2, df, fixef.rm = "none")

# Sargan on sqrt(w)-transformed data with dummies, the definition.
r <- sqrt(df$wt / mean(df$wt))
Z <- r * cbind(model.matrix(~ factor(id), df), df$w, df$z1, df$z2)
e <- r * resid(ivw)
sargan <- nrow(df) * sum(qr.fitted(qr(Z), e)^2) / sum(e^2)

write_json(list(
  fe = c(describe(fit), list(adj_r2 = as.numeric(r2(fit, "ar2")))),
  fe_within_r2 = as.numeric(r2(one, "wr2")),
  fe_plain_hc0 = se(plain, "hetero", ssc = ssc(K.adj = FALSE)),
  iv = c(describe(ivw), list(f = as.numeric(fitstat(ivw, "ivf")[[1]]$stat), sargan = sargan)),
  iv_plain_hc0 = se(iv0, "hetero", ssc = ssc(K.adj = FALSE))
), args[2], auto_unbox = TRUE, digits = 15, pretty = TRUE)
