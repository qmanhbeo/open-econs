# Roodman (2009), on the data of Arellano & Bond (1991)

*How to do xtabond2: An introduction to difference and system GMM in Stata*, Stata
Journal 9(1), 86-136. The data are from Arellano and Bond (1991), *Some Tests of
Specification for Panel Data*, Review of Economic Studies 58(2), 277-297.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)

The system-GMM example:

```python
vm.abond("n ~ w + wL1 + k + kL1 + C(year)", data=df, entity="id", time="year",
         system=True, step="one-step", collapse=False,
         exogenous={"C(year)": "level"}, gmm_lags={"wL1": None, "kL1": None})
# lag of employment: .9356053, as Stata prints
```

It is the equivalent of

```stata
xtabond2 n L.n L(0/1).(w k) yr*, gmmstyle(L.(n w k)) ivstyle(yr*, equation(level)) robust small
```

## Run it

With [uv](https://docs.astral.sh/uv/), which installs everything for you:

```bash
uv run replicate.py
```

Or with pip:

```bash
pip install "verimetrics>=2.3.0" pyreadr
python replicate.py
```

## How close is it?

146 of 147 published numbers match, most of them to seven digits.

- **The Sargan statistic of system GMM** is 157.54 here and 186.90 in the article. The
  article's version of `xtabond2` divided the error variance by the 891 observations in
  levels instead of the 751 in differences, which its change log lists as a bug fixed in
  version 2.8.3. 157.54 x 891/751 is 186.90.
- **Two models use the option `small`.** Its finite-sample factor has changed since
  2009, so the script applies the old one, N/(N - K + 1), to the standard errors. The
  difference is in the sixth digit.

## Notes

- **Not reproduced:** the 2SLS regression with hand-made GMM instruments (section 3),
  the difference-in-Hansen tests, and the year coefficients of the difference models.
- **Data** is the authors' panel as packaged in the R package
  [panelvar](https://github.com/cran/panelvar), downloaded from a pinned commit and
  verified by checksum. It is not redistributed here.
