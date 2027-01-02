# Christensen (2019), ordered logit on the wine data

*Cumulative Link Models for Ordinal Regression with the R Package ordinal*,
the article that ships with the R package `ordinal`. Its running example is
Randall's (1989) wine experiment: nine judges rated the bitterness of wine on a
scale of 1 to 5, at two temperatures and with or without skin contact, 72
ratings in all.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** [the two models](results/clm.tex) built with
  `vm.etable`, in LaTeX. The thresholds are not in it: `etable` shows what
  `tidy()` lists, which is the slopes.

```python
fm1 = vm.ologit("rating ~ tempwarm + contactyes", wine, vcov="iid")
fm1.coefficients["tempwarm"]          # 2.5031
fm1.vcov().loc["cut2", "cut2"] ** .5  # 0.4379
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

It needs the `ologit()` fix made alongside this replication, so a verimetrics
release after 2.2.0. It downloads 1 KB and takes a few seconds.

## How close is it?

All 24 published numbers checked match at the printed precision:

- **`summary(fm1)` (12 numbers):** both slopes and the four thresholds, with
  their standard errors.
- **Fit statistics and tests (12 numbers):** log-likelihoods and AICs of four
  models, the likelihood-ratio statistics from `anova`, `drop1` and `add1`, and
  the type III Wald chi-squares.

## What replicating it found

Before this replication, **`vcov()` of `ologit()` and `oprobit()` with
`vcov="iid"` had the wrong cutpoint rows.** It returned statsmodels' covariance
of its internal parameters (the first cutpoint, then the logs of the gaps
between cutpoints) under the labels `cut2`, `cut3`, ...: the standard error of
the second threshold came out 0.1999 instead of 0.4379. Slope standard errors
were right. It is fixed and recorded in
[methodology/limited/ordered.md](../../methodology/limited/ordered.md).

## Notes

- **Cutpoint standard errors** are not in `tidy()` or `summary()`; the script
  takes them from `vcov()`.
- **Default errors:** `vm.ologit()` defaults to robust (HC1) errors, like
  Stata's `vce(robust)`. The article's are model-based, so the script sets
  `vcov="iid"`.
- **Not reproduced:** partial proportional odds (`nominal = ~contact`), scale
  effects, the flexible and complementary log-log links, profile-likelihood
  intervals and the soup examples. `vm.ologit()` and `vm.oprobit()` offer none
  of these.
- **Printed values** are from `inst/doc/clm_article.pdf` at commit `1a2775c`
  of the CRAN mirror of `ordinal`, the same commit as the data.
