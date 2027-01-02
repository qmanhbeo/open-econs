# Autor, Dorn & Hanson (2013), Table 3

*The China Syndrome: Local Labor Market Effects of Import Competition in the
United States*, American Economic Review 103(6), 2121-2168.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** Table 3 built with `vm.etable`, in LaTeX:
  [panel I](results/table3_panel_1.tex) and [panel II](results/table3_panel_2.tex)

The paper's main estimate:

```python
vm.iv("d_sh_empl_mfg ~ t2 | shock ~ IV", data=df, weights="weights", cluster="statefip")
# -0.746 (0.068), as published
```

## Run it

With [uv](https://docs.astral.sh/uv/), which installs everything for you:

```bash
uv run replicate.py
```

Or with pip:

```bash
pip install "verimetrics>=2.1.0"
python replicate.py
```

## How close is it?

All 60 published numbers match at the precision the paper prints: every
coefficient and standard error in the six columns, and the first stage.

## Notes

- **First-stage standard errors.** The table note says standard errors are
  clustered by state. That holds for the main panel. The printed first-stage
  errors are only reproduced, in all six columns, by heteroskedasticity-robust
  errors without clustering. Clustered ones are slightly larger (0.091 instead
  of 0.087 in column 6).
- **Data** is the authors' commuting-zone data as distributed with the R package
  [ShiftShareSE](https://github.com/cran/ShiftShareSE), downloaded from a pinned
  commit and verified by checksum. It is not redistributed here. It has the
  variables for Table 3 only, so the other tables are not replicated.
- This checks that the published regressions can be reproduced. On inference with
  shift-share instruments, see Adao, Kolesar and Morales (2019), *Quarterly
  Journal of Economics* 134(4).
