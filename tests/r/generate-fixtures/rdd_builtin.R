#!/usr/bin/env Rscript
# rdd_builtin.R - reference for rdd()'s built-in local linear estimator
# (the path used when rdrobust is not installed, or bandwidth_select="ik").
#
# R's rdrobust is the reference implementation.  This script transcribes, in
# base R, the parts of rdrobust 2.x that the conventional estimate and its
# standard error use when the bandwidth is given (h = b, p = 1, triangular
# kernel), so the fixture does not depend on an installed rdrobust:
#   - sample: each side keeps the observations with positive kernel weight,
#     w = (1 - |x - c| / h) > 0, so points at exactly |x - c| = h drop out;
#   - vce = "nn": rdrobust_res() nearest-neighbour residuals with matches = 3,
#     where a block of tied running values enters as a whole (dups / dupsid)
#     and two distances count as equal within a relative sqrt(eps);
#   - vce = "hc0": plain residuals from the side's local linear fit;
#   - sharp SE^2 = V_l + V_r; fuzzy tau = tau_Y / tau_T with
#     V = V_Y / tau_T^2 - 2 tau_Y C_YT / tau_T^3 + tau_Y^2 V_T / tau_T^4,
#     every piece summed over the two sides.
# The transcription was checked against the authors' Python rdrobust (2.1.4)
# on this input: every number below agrees to machine precision.
#
# Args: argv[1] = input csv, argv[2] = output json.

library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])

nn_res <- function(X, y, matches = 3) {
  # rdrobust_res(vce = "nn") from R rdrobust, functions.R (rdpackages/rdrobust
  # b879aeb); Stata's rdrobust_functions.do does the same.  X is sorted.
  n <- length(X)
  runs <- rle(as.vector(X))
  dups <- rep(runs$lengths, runs$lengths)
  dupsid <- sequence(runs$lengths)
  nn_tol_eps <- sqrt(.Machine$double.eps)
  res <- numeric(n)
  for (pos in 1:n) {
    rpos <- dups[pos] - dupsid[pos]
    lpos <- dupsid[pos] - 1
    while (lpos + rpos < min(c(matches, n - 1))) {
      if (pos - lpos - 1 <= 0) rpos <- rpos + dups[pos + rpos + 1]
      else if (pos + rpos + 1 > n) lpos <- lpos + dups[pos - lpos - 1]
      else {
        dleft <- X[pos] - X[pos - lpos - 1]
        dright <- X[pos + rpos + 1] - X[pos]
        nn_tol <- max(dleft, dright) * nn_tol_eps
        if (dleft - dright > nn_tol) rpos <- rpos + dups[pos + rpos + 1]
        else if (dright - dleft > nn_tol) lpos <- lpos + dups[pos - lpos - 1]
        else {
          rpos <- rpos + dups[pos + rpos + 1]
          lpos <- lpos + dups[pos - lpos - 1]
        }
      }
    }
    ind_J <- max(c(0, (pos - lpos))):min(c(n, (pos + rpos)))
    y_J <- sum(y[ind_J]) - y[pos]
    Ji <- length(ind_J) - 1
    res[pos] <- sqrt(Ji / (Ji + 1)) * (y[pos] - y_J / Ji)
  }
  res
}

# One side: intercept and its influence terms psi_i, so that V = sum(psi^2)
# and the covariance of two outcomes is sum(psi_a * psi_b).
side <- function(x, v, cutoff, h, vce) {
  w <- pmax(0, 1 - abs(x - cutoff) / h)
  keep <- w > 0
  o <- order(x[keep])
  X <- x[keep][o]; W <- w[keep][o]; V <- v[keep][o]
  R <- cbind(1, X - cutoff)
  invG <- solve(crossprod(R, W * R))
  beta <- invG %*% crossprod(R, W * V)
  r <- if (vce == "nn") nn_res(X, V) else as.numeric(V - R %*% beta)
  psi <- as.numeric((R %*% invG)[, 1] * W * r)
  list(b = beta[1], psi = psi, n = length(X))
}

estimate <- function(h, vce, fuzzy) {
  yl <- side(df$x[df$x < 0], df$y[df$x < 0], 0, h, vce)
  yr <- side(df$x[df$x >= 0], df$y[df$x >= 0], 0, h, vce)
  tau_y <- yr$b - yl$b
  vy <- sum(yl$psi^2) + sum(yr$psi^2)
  out <- list(n_left = yl$n, n_right = yr$n)
  if (!fuzzy) {
    return(c(out, list(effect = tau_y, se = sqrt(vy))))
  }
  tl <- side(df$x[df$x < 0], df$t[df$x < 0], 0, h, vce)
  tr <- side(df$x[df$x >= 0], df$t[df$x >= 0], 0, h, vce)
  tau_t <- tr$b - tl$b
  vt <- sum(tl$psi^2) + sum(tr$psi^2)
  cyt <- sum(yl$psi * tl$psi) + sum(yr$psi * tr$psi)
  v <- vy / tau_t^2 - 2 * tau_y * cyt / tau_t^3 + tau_y^2 * vt / tau_t^4
  c(out, list(effect = tau_y / tau_t, se = sqrt(v)))
}

out <- list()
for (h in c(0.5, 0.237)) {
  for (vce in c("nn", "hc0")) {
    for (fz in c(FALSE, TRUE)) {
      key <- sprintf("%s_%s_h%s", if (fz) "fuzzy" else "sharp", vce, h)
      out[[key]] <- c(list(h = h), estimate(h, vce, fz))
    }
  }
}
write_json(out, args[2], auto_unbox = TRUE, digits = 15)
