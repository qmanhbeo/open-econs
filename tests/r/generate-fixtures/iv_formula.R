# iv_formula.R -- R ground truth for formula operators in iv().
# AER::ivreg needs the exogenous terms on both sides of `|`.  Fixed effects are
# dummies.  Standard errors are the classical ones, s2 = SSR/(N-K).
# I(z1^2) and the like are R's spelling of Python's I(z1**2).
args <- commandArgs(trailingOnly = TRUE)
library(AER)
library(jsonlite)

df <- read.csv(args[1])
df$g <- factor(df$g)
df$b <- factor(df$b)
df$id <- factor(df$id)

out <- function(formula) {
  s <- coef(summary(ivreg(formula, data = df)))
  s <- s[!grepl("^factor\\(id\\)|^id", rownames(s)), , drop = FALSE]
  list(coef = I(unname(s[, 1])), se = I(unname(s[, 2])))
}

write_json(list(
  no_constant        = out(y ~ 0 + w + x | 0 + w + z1 + z2),
  interaction        = out(y ~ w + v + w:v + x | w * v + z1 + z2),
  square             = out(y ~ w + I(w^2) + x | w + I(w^2) + z1 + z2),
  removed_term       = out(y ~ w + x | w + z1 + z2),
  factor_control     = out(y ~ g + w + x | g + w + z1 + z2),
  log_outcome        = out(log(py) ~ w + x | w + z1 + z2),
  endog_square       = out(y ~ w + x + I(x^2) | w + z1 * z2),
  endog_factor       = out(y ~ w + b | w + z1 + z2),
  instr_interaction  = out(y ~ w + x | w + z1 * z2),
  instr_square       = out(y ~ w + x | w + z1 + I(z1^2)),
  fe_interaction     = out(y ~ w + v + w:v + x + id - 1 | w * v + z1 + z2 + id - 1),
  fe_factor_control  = out(y ~ g + w + x + id | g + w + z1 + z2 + id),
  fe_log_outcome     = out(log(py) ~ w + x + id | w + z1 + z2 + id),
  fe_endog_factor    = out(y ~ w + b + id | w + z1 + z2 + id),
  fe_instr_interaction = out(y ~ w + x + id | w + z1 * z2 + id),
  fe_instr_factor    = out(y ~ w + x + id | w + g + z1 + id)
), args[2], auto_unbox = TRUE, digits = 15, pretty = TRUE)
