# Zeileis, Kleiber & Jackman (2008), count models for doctor visits

*Regression Models for Count Data in R*, Journal of Statistical Software 27(8).
The data are Deb and Trivedi's (1997) NMES 1988 sample: 4,406 Americans aged
66 and over, and how often each visited a physician's office.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** [Table 2](results/table2.tex), its Poisson and
  negative binomial columns, built with `vm.etable`, in LaTeX

```python
vm.nbreg("ofp ~ hosp + healthpoor + healthexcellent + numchron + gendermale"
         " + school + privinsyes", df, dispersion="const", vcov="iid", convention="r")
# hosp 0.218 (0.020), log-likelihood -12170.6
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

It needs the `nbreg()` and `poisson()` fixes made alongside this replication,
so a verimetrics release after 2.2.0. It downloads 60 KB and takes a few
seconds.

## How close is it?

59 of the 60 published numbers checked match at the printed precision:

- **Poisson, Section 3.2 (14 numbers, 6 decimals):** every slope and its
  model-based standard error.
- **Table 2 (46 numbers):** the Poisson, robust Poisson and negative binomial
  columns, and both log-likelihoods.

The one miss is a robust standard error, 0.078 against 0.077 for
`healthexcellent`: the paper uses R's `sandwich()` (HC0), and `vm.poisson()`
offers only HC1, whose variance is N/(N-K) = 1.0016 times larger.

## What replicating it found

Before this replication:

- **`nbreg()` did not reach the maximum likelihood** on this data: log-likelihood
  -12242.4 instead of -12170.6, and `hosp` 0.287 instead of 0.218. On samples of
  a few thousand rows its optimizer stopped with a "precision loss" flag at the
  right answer, and the code then replaced that answer with an unconverged
  fallback, without a warning. It failed the same way on six simulated samples
  of this size.
- **`poisson(vcov="iid")` returned robust standard errors** (0.022 instead of
  0.006 for `hosp`) while saying they were `iid`.

Both are fixed and recorded in
[methodology/limited/nbreg.md](../../methodology/limited/nbreg.md) and
[methodology/limited/poisson.md](../../methodology/limited/poisson.md).

## Notes

- **Not reproduced:** the Poisson intercept, because `vm.poisson()` requires a
  fixed effect (a pooled Poisson is not offered), so the script absorbs the
  intercept in one fixed effect for the whole sample; the quasi-Poisson, hurdle
  and zero-inflated columns (not in verimetrics); and the paper's 6-decimal
  sandwich table (HC0, see above).
- **`vm.poisson()` takes plain column names only**, not `C(health)`, so the
  script builds the paper's dummies itself.
- **`dispersion="const"` is NB2** in verimetrics (variance mu + alpha mu^2),
  what Stata calls `dispersion(mean)`. The names are the other way round from
  Stata's.
- **Printed values** are from the version of the article that ships as the
  vignette of the R package pscl 1.5.9, which says its results were recomputed
  with R 4.4.0. We could not compare it with the 2008 printing digit by digit.
- **Data** is NMES 1988 as packaged in the R package
  [AER](https://github.com/cran/AER) (`NMES1988`, the paper's `DebTrivedi`
  with other variable names), downloaded from a pinned commit and verified by
  checksum. It is not redistributed here.
