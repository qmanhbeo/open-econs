# Koenker, quantile regression on Engel's food expenditure data

*Quantile Regression in R: A Vignette*, by Roger Koenker, shipped with the R
package `quantreg`. The data are Engel's (1857) 235 Belgian working-class
households: annual income and food expenditure, in Belgian francs.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** [Table 1](results/table1.tex) built with
  `vm.etable`, in LaTeX, with standard errors where the vignette prints
  rank-inversion intervals

```python
vm.quantile_reg("foodexp ~ income", engel, tau=0.5).coefficients
# Intercept 81.4822474, income 0.5601806
```

## Run it

With [uv](https://docs.astral.sh/uv/):

```bash
uv run replicate.py
```

Or with pip:

```bash
pip install verimetrics pyreadr
python replicate.py
```

It works with verimetrics 2.2.0. It downloads 4 KB and takes a few seconds.

## How close is it?

All 12 published numbers checked match at the printed precision:

- **Median regression (2 numbers, 7 decimals):** intercept and slope.
- **Table 1, Engel's Law (10 numbers):** intercept and slope at the 5th, 25th,
  50th, 75th and 95th percentiles, with income centred at its mean.

## What replicating it found

Nothing to fix. Alongside the replication, `quantile_reg()` was also compared
with `quantreg::rq(method = "br")` and `summary(se = "ker")` on a small data set
with tied outcomes, a missing value, a factor, shuffled rows, repeated row
labels and quantiles where the solution is not unique. Coefficients and
standard errors agreed.

## Notes

- **Not reproduced:** the rank-inversion confidence intervals (the default in
  `summary.rq` and the brackets in Table 1), the Hall-Sheather `se = "nid"`
  standard errors, and the `anova()` test of equal slopes across quantiles.
  `vm.quantile_reg()` offers none of these: its analytic errors are Stata's
  i.i.d. sparsity estimate or R's Powell kernel (`convention="r"`).
- **Printed values** are from `inst/doc/rq.pdf` at commit `43abb16` of the CRAN
  mirror of `quantreg` (version 6.1), the same commit as the data.
