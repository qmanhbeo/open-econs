#!/usr/bin/env Rscript
# did_cs_multi.R - Callaway & Sant'Anna (2021) on a panel with several treated
# cohorts, the case the did_cs / did_cs_unbalanced fixtures (one cohort) do not
# reach.
#
# R's did package is the reference.  This script transcribes, in base R, what
# did 2.x (bcallaway11/did, commit 9ead26b) computes for
#   att_gt(est_method = "reg", xformla = ~1, panel = TRUE, base_period =
#          "varying", bstrap = FALSE, cband = FALSE)
# followed by aggte(type = "simple" / "dynamic" / "group" / "calendar"),
# post-treatment cells only:
#   - ATT(g,t) = mean dY | G = g  -  mean dY | controls, dY = Y_t - Y_b, b the
#     last period before g (g - 1 unless the panel skips it);
#     controls are G = 0 (nevertreated) or G = 0 or G > t (notyettreated);
#   - its influence function from DRDID::reg_did_panel with an intercept only,
#     IF = D (dY - mu1) / p1 - (1 - D)(dY - mu0) / p0 on the cell's units, then
#     scaled by n / n_cell and set to 0 for units outside the cell (att_gt);
#   - aggregation weights pg = P(G = g) over all units, the estimated-weight
#     term wif() and get_agg_inf_func() from R/compute.aggte.R;
#   - SE = sqrt(mean(IF^2) / n), or sqrt(sum_c (sum_{i in c} IF_i)^2) / n when
#     clustered on a variable other than the unit (getSE()).
# On the did package's mpdta data this code reproduces every point estimate
# printed in the package README.
#
# Args: argv[1] = input csv, argv[2] = output json.

library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
df_all <- read.csv(args[1])
setup <- function(df) {
  ids <- sort(unique(df$id))
  n <<- length(ids)
  G <<- sapply(ids, function(i) df$g[df$id == i][1])
  cl <<- sapply(ids, function(i) df$cl[df$id == i][1])
  tlist <<- sort(unique(df$time))
  Y <<- sapply(tlist, function(t) df$y[df$time == t][order(df$id[df$time == t])])
  glist <<- sort(unique(G[G > 0]))
}

getSE <- function(f, cluster = NULL) {
  if (is.null(cluster)) sqrt(mean(f^2) / n) else sqrt(sum(rowsum(f, cluster)^2)) / n
}

wif <- function(keepers, pg, group) {
  sp <- sum(pg[keepers])
  centered <- sapply(keepers, function(k) 1 * (G == group[k]) - pg[k])
  centered <- matrix(centered, nrow = n)
  if1 <- centered / sp
  if2 <- rowSums(centered) %*% t(pg[keepers] / sp^2)
  if1 - if2
}

agg <- function(att, inf, whichones, w, wf = NULL) {
  f <- inf[, whichones, drop = FALSE] %*% w
  if (!is.null(wf)) f <- f + wf %*% as.matrix(att[whichones])
  as.numeric(f)
}

run <- function(control, cluster) {
  cells <- NULL; inf <- NULL
  for (g in glist) for (t in tlist[tlist >= g]) {
    # base period: the last period before g (varying base), by position
    base <- max(tlist[tlist < g])
    dy <- Y[, match(t, tlist)] - Y[, match(base, tlist)]
    D <- G == g
    C <- if (control == "never") G == 0 else (G == 0 | G > t)
    s <- D | C
    p1 <- mean(D[s]); p0 <- mean(C[s])
    mu1 <- mean(dy[D]); mu0 <- mean(dy[C])
    f <- numeric(n)
    f[s] <- (D[s] * (dy[s] - mu1) / p1 - C[s] * (dy[s] - mu0) / p0) * (n / sum(s))
    cells <- rbind(cells, data.frame(g = g, t = t, att = mu1 - mu0))
    inf <- cbind(inf, f)
  }
  pgc <- sapply(glist, function(g) mean(G == g))
  pg <- pgc[match(cells$g, glist)]
  cells$se <- apply(inf, 2, getSE, cluster = cluster)
  att <- cells$att
  out <- list(cells = cells)
  # simple
  k <- seq_len(nrow(cells))
  f <- agg(att, inf, k, pg[k] / sum(pg[k]), wif(k, pg, cells$g))
  out$simple <- list(att = sum(att * pg) / sum(pg), se = getSE(f, cluster))
  # dynamic (e >= 0)
  e <- cells$t - cells$g
  es <- sort(unique(e))
  dyn <- sapply(es, function(ee) { w <- which(e == ee); sum(att[w] * pg[w] / sum(pg[w])) })
  dinf <- sapply(es, function(ee) { w <- which(e == ee); agg(att, inf, w, pg[w] / sum(pg[w]), wif(w, pg, cells$g)) })
  dinf <- matrix(dinf, nrow = n)
  out$dynamic <- list(e = es, att = dyn, se = apply(dinf, 2, getSE, cluster = cluster),
                      overall_att = mean(dyn), overall_se = getSE(rowMeans(dinf), cluster))
  # group
  gatt <- sapply(glist, function(g) mean(att[cells$g == g]))
  ginf <- sapply(glist, function(g) { w <- which(cells$g == g); agg(att, inf, w, pg[w] / sum(pg[w])) })
  ginf <- matrix(ginf, nrow = n)
  f <- agg(gatt, ginf, seq_along(glist), pgc / sum(pgc), wif(seq_along(glist), pgc, glist))
  out$group <- list(g = glist, att = gatt, se = apply(ginf, 2, getSE, cluster = cluster),
                    overall_att = sum(gatt * pgc) / sum(pgc), overall_se = getSE(f, cluster))
  # calendar
  ts <- sort(unique(cells$t))
  catt <- sapply(ts, function(tt) { w <- which(cells$t == tt); sum(att[w] * pg[w] / sum(pg[w])) })
  cinf <- sapply(ts, function(tt) { w <- which(cells$t == tt); agg(att, inf, w, pg[w] / sum(pg[w]), wif(w, pg, cells$g)) })
  cinf <- matrix(cinf, nrow = n)
  out$calendar <- list(t = ts, att = catt, se = apply(cinf, 2, getSE, cluster = cluster),
                       overall_att = mean(catt), overall_se = getSE(rowMeans(cinf), cluster))
  out
}

setup(df_all)
out <- list(
  never = run("never", NULL),
  notyet = run("notyet", NULL),
  never_cluster = run("never", cl)
)
# A period missing from the panel (time 5): cohort 6 then compares with time 4.
setup(df_all[df_all$time != 5, ])
out$never_gap <- run("never", NULL)
write_json(out, args[2], digits = 15, auto_unbox = TRUE, pretty = TRUE)
