# Sun & Abraham (2021), the staggered-adoption example in fixest

*Estimating Dynamic Treatment Effects in Event Studies with Heterogeneous
Treatment Effects*, Journal of Econometrics 225(2). The R package `fixest`
implements the estimator as `sunab()` and shows it in its walkthrough
vignette on `base_stagg`: 95 simulated units over 10 years, treated from
years 2 to 10 or never (cohort coded 10000), with an average true effect of -1.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** [the cohort-by-period estimates](results/sunab.tex)
  built with `vm.etable`, in LaTeX. The ATT is not in it: `etable` shows
  coefficients only.

```python
fit = vm.did_sa(base_stagg, outcome="y", cohort="year_treated", period="year",
                entity="id", time="year", covariates=["x1"])
fit.att, fit.att_se   # -1.133749, 0.194764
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

It needs the `did_sa()` fixes made alongside this replication, so a
verimetrics release after 2.2.0. It downloads 30 KB and takes a few seconds.

## How close is it?

All 40 published numbers checked match at the printed precision:

- **`summary(res_sa20, agg = "att")` (6 numbers):** the ATT and the
  coefficient of `x1` with their standard errors, the number of observations
  and the adjusted R-squared.
- **Cohort-by-period estimates (34 numbers, 4 decimals):** the 17 cells the
  vignette prints, with standard errors.

## What replicating it found

Before this replication, 37 of the 40 numbers differed, from three bugs in
`did_sa()`:

- **Never-treated units coded with a cohort outside the sample years were
  treated as a cohort.** fixest, and the walkthrough, code them 10000;
  `did_sa()` gave that "cohort" a dummy for every year, which removed the
  never-treated units from the comparison. The first cell came out 5.73
  instead of 0.35.
- **The ATT was the event-time-0 average**, not the average of every cell from
  event time 0 on: -5.19 instead of -1.13.
- **R-squared was wrong**: -84.6 where fixest's adjusted R-squared is 0.888.

All are fixed and recorded in
[methodology/causal_inference/did_sa.md](../../methodology/causal_inference/did_sa.md).

## Notes

- **Standard errors** are IID, as printed. `did_sa()` uses them when no
  `cluster` is given.
- **Not reproduced:** the RMSE and within R-squared, which `did_sa()` does not
  report, and the naive two-way fixed effects event study.
- **Printed values** are from `inst/doc/fixest_walkthrough.html` at commit
  `166c3b7` of the CRAN mirror of `fixest`, the same commit as the data. The
  vignette's text says the never treated are coded 1000; the data at that
  commit code them 10000.
