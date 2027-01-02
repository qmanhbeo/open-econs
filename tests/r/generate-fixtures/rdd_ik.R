#!/usr/bin/env Rscript
# rdd_ik.R - reference for rdd(bandwidth_select="ik").
#
# Imbens and Kalyanaraman's bandwidth as set out in cemmap working paper
# CWP05/10 (2010), Section 4.2, written out in base R step by step:
#   1. h1 = 1.84 sd(x) N^(-1/5); f = (N_{h1,-} + N_{h1,+}) / (2 N h1);
#      s2_-, s2_+ = var(y) on [c - h1, c) and [c, c + h1].
#   2. m3 = 6 * (cubic coefficient) of lm(y ~ 1{x >= c} + (x-c) + (x-c)^2 +
#      (x-c)^3) on the whole sample; h2_pm = 3.56 (s2_pm / (f max(m3^2, .01)))^(1/7)
#      N_pm^(-1/7); m2_pm = 2 * (quadratic coefficient) of a quadratic on
#      [c - h2_-, c) and [c, c + h2_+].
#   3. r_pm = 720 s2_pm / (N2_pm h2_pm^4);
#      h = 3.4375 ((s2_- + s2_+) / (f ((m2_+ - m2_-)^2 + r_+ + r_-)))^(1/5) N^(-1/5).
# The same steps reproduce every intermediate value the paper prints for Lee's
# House data (h1 0.1445, f 0.8962, m3 -1.0119, h2 0.6057/0.6105, r 0.0275/0.0225,
# h 0.3005); see replication/lee2008_house_elections.
# The estimate and EHW (HC0) standard error at that bandwidth are rdrobust's
# conventional ones, transcribed as in rdd_builtin.R.
#
# Args: argv[1] = input csv, argv[2] = output json.

library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
c0 <- 0.1
X <- df$x; Y <- df$y; N <- length(X)
L <- X < c0; R <- !L

h1 <- 1.84 * sd(X) * N^(-1/5)
in_l <- L & X >= c0 - h1
in_r <- R & X <= c0 + h1
f <- (sum(in_l) + sum(in_r)) / (2 * N * h1)
s2_l <- var(Y[in_l]); s2_r <- var(Y[in_r])

d <- X - c0
m3 <- 6 * coef(lm(Y ~ I(X >= c0) + d + I(d^2) + I(d^3)))[5]
h2_l <- 3.56 * (s2_l / (f * max(m3^2, 0.01)))^(1/7) * sum(L)^(-1/7)
h2_r <- 3.56 * (s2_r / (f * max(m3^2, 0.01)))^(1/7) * sum(R)^(-1/7)
in2_l <- L & X >= c0 - h2_l
in2_r <- R & X <= c0 + h2_r
m2_l <- 2 * coef(lm(Y ~ d + I(d^2), subset = in2_l))[3]
m2_r <- 2 * coef(lm(Y ~ d + I(d^2), subset = in2_r))[3]
r_l <- 720 * s2_l / (sum(in2_l) * h2_l^4)
r_r <- 720 * s2_r / (sum(in2_r) * h2_r^4)
h <- 3.4375 * ((s2_l + s2_r) / (f * ((m2_r - m2_l)^2 + r_l + r_r)))^(1/5) * N^(-1/5)

side <- function(keep) {
  w <- pmax(0, 1 - abs(X - c0) / h)
  k <- keep & w > 0
  Rm <- cbind(1, d[k]); W <- w[k]
  invG <- solve(crossprod(Rm, W * Rm))
  beta <- invG %*% crossprod(Rm, W * Y[k])
  e <- as.numeric(Y[k] - Rm %*% beta)
  psi <- as.numeric((Rm %*% invG)[, 1] * W * e)
  list(b = beta[1], v = sum(psi^2), n = sum(k))
}
sl <- side(L); sr <- side(R)
out <- list(cutoff = c0, h = as.numeric(h), m3 = as.numeric(m3),
            m2_l = as.numeric(m2_l), m2_r = as.numeric(m2_r),
            effect = sr$b - sl$b, se_hc0 = sqrt(sl$v + sr$v),
            n_left = sl$n, n_right = sr$n)
write_json(out, args[2], auto_unbox = TRUE, digits = 15)
