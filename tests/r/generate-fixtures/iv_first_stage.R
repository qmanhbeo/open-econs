# iv_first_stage.R -- R ground truth for iv()'s weak-instrument diagnostics.
#   * f: AER's own "Weak instruments" test (AER:::ivdiag, what
#     summary(ivreg, diagnostics = TRUE) prints).  It tests the excluded
#     instruments only, with the covariance function passed as vcov.
#   * cragg_donald: from the smallest canonical correlation r between the
#     endogenous regressors and the instruments, both net of the controls:
#     (N - K) / L * r^2 / (1 - r^2).  A different route from verimetrics, which
#     uses the minimum eigenvalue.
args <- commandArgs(trailingOnly = TRUE)
library(AER)
library(sandwich)
library(jsonlite)

df <- read.csv(args[1])

covs <- list(
  iid = NULL,
  hc0 = function(m) vcovHC(m, type = "HC0"),
  hc1 = function(m) vcovHC(m, type = "HC1"),
  hc2 = function(m) vcovHC(m, type = "HC2"),
  hc3 = function(m) vcovHC(m, type = "HC3"),
  cluster = function(m) vcovCL(m, cluster = df$id, type = "HC1"),
  hac = function(m) NeweyWest(m, lag = 2, prewhite = FALSE, adjust = FALSE),
  hac_adjust = function(m) NeweyWest(m, lag = 2, prewhite = FALSE, adjust = TRUE)
)
weak <- function(fit) lapply(covs, function(v) {
  d <- AER:::ivdiag(fit, vcov. = v)
  I(unname(d[grepl("^Weak", rownames(d)), "statistic"]))
})
cragg <- function(endog, controls) {
  W <- model.matrix(controls, df)
  X <- as.matrix(df[endog])
  Z <- as.matrix(df[c("z1", "z2")])
  r <- min(cancor(lm.fit(W, X)$residuals, lm.fit(W, Z)$residuals,
                  xcenter = FALSE, ycenter = FALSE)$cor)
  (nrow(df) - ncol(W) - 2) / 2 * r^2 / (1 - r^2)
}

out <- list(
  one_endog = list(
    f = weak(ivreg(y ~ w + x1 | w + z1 + z2, data = df)),
    cragg_donald = cragg("x1", ~w)),
  no_controls = list(
    f = weak(ivreg(y ~ x1 | z1 + z2, data = df)),
    cragg_donald = cragg("x1", ~1)),
  two_endog = list(
    f = weak(ivreg(y ~ w + x1 + x2 | w + z1 + z2, data = df)),
    cragg_donald = cragg(c("x1", "x2"), ~w)),
  entity_fe = list(cragg_donald = cragg("x1", ~ w + factor(id)))
)
write_json(out, args[2], auto_unbox = TRUE, digits = 15, pretty = TRUE)
