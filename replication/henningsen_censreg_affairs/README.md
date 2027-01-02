# Henningsen, tobit for Fair's affairs data (censReg vignette)

*Estimating Censored Regression Models in R using the censReg Package*, by Arne
Henningsen, the vignette of the R package `censReg`. It fits Fair's (1978)
model of the number of extramarital affairs in the past year: 601 people, 451
of whom report none, so the outcome is censored at zero.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** [both tobit fits](results/tobit.tex) built with
  `vm.etable`, in LaTeX. Sigma is not in it: `etable` shows the regressors
  that `tidy()` lists.

```python
vm.tobit("affairs ~ age + yearsmarried + religiousness + occupation + rating",
         affairs, left=0, vcov="iid")
# Intercept 8.1741974, log(sigma) 2.1098592, log-likelihood -705.5762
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

It needs the `tobit()` fix made alongside this replication, so a verimetrics
release after 2.2.0. It downloads 9 KB and takes a few seconds.

## How close is it?

All 32 published numbers checked match at the printed precision:

- **`summary(estResult)` (18 numbers):** the six coefficients and log(sigma)
  with their standard errors, the log-likelihood and the counts of censored
  and uncensored observations.
- **`cbind(coef(...))` (14 numbers, 7 decimals):** the same model, and the
  model for minus the number of affairs censored from the right at zero.

## What replicating it found

Before this replication, **`tobit()` stopped short of the maximum**: the
intercept was 8.1741504 instead of 8.1741974, and the right-censored version
gave -8.1742294, so the two fits of the same model disagreed in the fifth
decimal. 13 of the 32 numbers differed. Its optimizers differenced the
log-likelihood to get gradients, which is too coarse along a flat direction.
The fit now finishes with Newton steps on the exact score. The model-based
standard errors also moved closer to R (a few 1e-7 off before, about 1e-9
now). Both are recorded in
[methodology/limited/tobit.md](../../methodology/limited/tobit.md).

## Notes

- **log(sigma):** censReg estimates log(sigma). verimetrics reports sigma;
  the script takes `log_scale` and the standard error se(sigma)/sigma from
  `vcov(full=True)`, as censReg's delta method does in reverse.
- **Default errors:** `vm.tobit()` defaults to robust (HC1) errors, like
  Stata's `vce(robust)`. The vignette's are model-based, so the script sets
  `vcov="iid"`.
- **Not reproduced:** the random-effects panel tobit of Section 3, on
  simulated data. `vm.tobit()` has no panel model.
- **Printed values** are from `inst/doc/censReg.pdf` at commit `5eb6b52` of
  the CRAN mirror of `censReg` (version 0.5-40). The data come from the R
  package AER, as in the vignette.
