# Acemoglu, Naidu, Restrepo & Robinson (2019), Table 2

*Democracy Does Cause Growth*, Journal of Political Economy 127(1), 47-100.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** Table 2 built with `vm.etable`, in LaTeX:
  [within columns](results/table2_within.tex) and
  [GMM columns](results/table2_gmm.tex). These hold the coefficients only;
  `etable` has no rows for the long-run effects and tests.

Column (7), Arellano-Bond GMM with four lags of GDP:

```python
vm.abond("y ~ dem + C(year)", data=df, entity="wbcode2", time="year", lags=4,
         step="one-step", exogenous=["C(year)"], collapse=False, small=False,
         gmm_lags={"y": (2, None), "dem": (1, None)})
# dem 0.875 (0.374): GDP 16.4% higher in the long run
```

## Run it

With [uv](https://docs.astral.sh/uv/), which installs everything for you:

```bash
uv run replicate.py
```

Or with pip:

```bash
pip install "verimetrics>=2.2.0"
python replicate.py
```

It downloads 24 MB and takes about a minute.

## How close is it?

All 130 published numbers in columns (1) to (8) match at the precision the paper
prints: coefficients, standard errors, long-run and 25-year effects, tests and
sample sizes.

## Notes

- **Not reproduced:** columns (9) to (12), which use the estimator of Hahn, Hausman
  and Kuersteiner (not in verimetrics), and the unit root tests.
- **Instruments:** GDP from two years back and democracy from one year back, every
  available lag, separately for each year. That makes about 2,500 instruments for
  175 countries; the authors discuss the bias this can cause.
- **Data** is the authors' file as packaged in
  [xmarquez/democracyData](https://github.com/xmarquez/democracyData), downloaded
  from a pinned commit and verified by checksum. It is not redistributed here.
- This checks that the published numbers can be reproduced, not whether the
  conclusion holds. See Eberhardt (2019), *Democracy Does Cause Growth: Comment*,
  CEPR Discussion Paper 13659.
