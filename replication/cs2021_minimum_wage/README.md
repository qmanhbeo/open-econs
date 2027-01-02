# Callaway & Sant'Anna (2021), minimum wages and teen employment

*Difference-in-Differences with Multiple Time Periods*, Journal of Econometrics
225(2). This is the worked example in the authors' R package `did`: log teen
employment in 500 US counties, 2003-2007, where the county's state raised its
minimum wage in 2004, 2006 or 2007, or not at all. `mpdta` is a subset of the
paper's data, so these are the README's numbers, not the paper's tables.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Tables for a paper:** built with `vm.etable`, in LaTeX:
  [group-time ATTs](results/att_gt.tex) and
  [event-study and group aggregations](results/aggregations.tex). The overall
  effects are not in them: `etable` shows coefficients only.

```python
out = vm.did_cs(mpdta, outcome="lemp", entity="countyreal", time="year",
                cohort="first.treat", method="reg", control_cohorts="never_treated")
out.aggte(type="group").att   # -0.031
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

It needs the `did_cs()` fixes made alongside this replication, so a
verimetrics release after 2.2.0. It downloads 28 KB and takes a few seconds.

## How close is it?

All 16 published point estimates match at the printed precision (4 decimals):

- **Group-time ATTs (7):** every post-treatment cell.
- **Event study (5):** event times 0 to 3 and the overall effect.
- **Group effects (4):** each cohort and the overall effect.

The README's standard errors come from R's multiplier bootstrap (999 random
draws), so the script shows them next to verimetrics' analytic standard errors
and does not count them. verimetrics' analytic errors match a base-R
transcription of `did`'s analytic formulas
(`tests/r/generate-fixtures/did_cs_multi.R`) to 1e-10 on simulated data; they
are not checked against the `did` package itself, which could not be installed
here.

## What replicating it found

Before this replication:

- **The overall group effect was wrong:** -0.0429 instead of -0.031. It
  averaged the cohorts equally, where `did` weights each cohort by its share of
  treated units.
- **Every aggregated standard error was wrong:** the overall group effect had
  0.0225 instead of `did`'s analytic 0.0124, event time 0 had 0.0177 instead of
  0.0118. They averaged cell variances, which ignores that cells share control
  units and that the weights are estimated.
- **Cell standard errors depended on the other cohorts** in the data
  (`method="dripw"`), and `method="reg"` cells used a stacked regression whose
  errors differed from `did`'s (0.02334 against 0.02325).
- **`bootstrap=True` moved the point estimate** to the mean of the draws.
- **A panel missing the year before a cohort started lost that cohort** without
  a warning: `mpdta` without 2005 dropped the 2006 cohort from every estimate.

All are fixed and recorded in
[methodology/causal_inference/did_cs.md](../../methodology/causal_inference/did_cs.md).

## Notes

- **Not reproduced:** the pre-treatment cells (for example, the 2006 cohort in
  2004), the negative event times and the pre-test p-value. `vm.did_cs()` does
  not report pre-treatment cells.
- **Control group:** the README uses never-treated counties, which is `did`'s
  default. verimetrics' default is `control_cohorts="not_yet_treated"`, so the
  script sets it.
- **Printed values** are from the README at commit `9ead26b` of
  `bcallaway11/did`, the same commit as the data.
