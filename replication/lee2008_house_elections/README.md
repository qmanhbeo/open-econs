# Lee (2008), House elections, and Imbens-Kalyanaraman's bandwidth on his data

*Randomized Experiments from Non-random Selection in U.S. House Elections*,
Journal of Econometrics 142(2), 675-697. And Imbens and Kalyanaraman,
*Optimal Bandwidth Choice for the Regression Discontinuity Estimator*, cemmap
working paper CWP05/10 (2010), whose Table 1 uses Lee's data.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** Lee's [Table II](results/table2.tex) built with
  `vm.etable`, in LaTeX, with HC1 standard errors (see Notes).

A party that barely wins a House seat gets about 8 points more of the vote next
time than one that barely loses:

```python
vm.rdd(df, outcome="demsharenext", running="difdemshare", cutoff=0.0,
       bandwidth_select="ik", vcov="HC0")
# h 0.3005, effect 0.0801 (0.0083)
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

It needs the `rdd()` fixes made alongside this replication (the
Imbens-Kalyanaraman bandwidth), so a verimetrics release after 2.2.0. It
downloads 100 KB and takes a few seconds.

## How close is it?

All 55 published numbers checked match at the precision the papers print:

- **Lee, Table II (30 estimates):** the effect of victory and every covariate
  coefficient in columns (1) to (8), least squares with a fourth-order
  polynomial on each side.
- **Imbens-Kalyanaraman, Table 1 (25 numbers):** their bandwidth computed by
  verimetrics (0.3005), and the local linear estimate and standard error at it
  and at six other printed bandwidths, plus the five global polynomial fits.

## What replicating it found

Before this replication, `rdd()`'s built-in estimator, which runs when the
`rdrobust` package is not installed and whenever `bandwidth_select="ik"`, gave
wrong numbers on this data:

- `bandwidth_select="ik"` returned 0.1912, not the Imbens-Kalyanaraman 0.3005:
  the selector was not their algorithm. Estimate 0.0735 (0.0101) instead of
  0.0801 (0.0083).
- The nearest-neighbour standard error ignored tied margins: 0.00768 instead of
  rdrobust's 0.00786 at h = 0.3005.

The same work found that the built-in fuzzy standard error left out the
covariance of reduced form and first stage, that points exactly on the bandwidth
edge were kept, and that missing values made the estimate NaN (in `rdd()`) or
were counted on the wrong side (in `density_test()`). All are fixed and recorded
in [methodology/causal/rdd.md](../../methodology/causal/rdd.md).

## Notes

- **Not reproduced:** Lee's standard errors, which are clustered by state,
  district and decade (the public file has no district or decade identifier);
  Lee's Table I (group means); and the uniform-kernel row of
  Imbens-Kalyanaraman's table (`rdd()` has only the triangular kernel). The
  other bandwidths in that table come from selectors verimetrics does not have,
  so the printed bandwidth is passed in and only the estimate and standard error
  are checked.
- **Which Imbens-Kalyanaraman?** Their algorithm changed between versions: the
  2009 NBER working paper gives 0.2649 on this data, the 2010 cemmap working
  paper 0.3005, and the R package `rddtools`, citing the 2012 journal article,
  0.2939. verimetrics follows the cemmap version, whose every intermediate value
  it reproduces; we could not read the journal article.
- **Standard errors** in Imbens-Kalyanaraman's table are Eicker-Huber-White
  (`vcov="HC0"`), not rdrobust's default nearest-neighbour ones; the global
  polynomial rows fit each side separately with homoskedastic errors. Neither
  is stated in the paper; both reproduce every printed digit.
- **Printed values** for Lee's table are from the author's final manuscript
  (`randomizerdfinal2.pdf` on his Princeton page), not the journal PDF.
- **Data** is Lee's file as packaged in the R package
  [RATest](https://github.com/cran/RATest) (`lee2008`, 6,558 elections),
  downloaded from a pinned commit and verified by checksum. It is not
  redistributed here.
