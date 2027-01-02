# Card & Krueger (1994), Tables 3 and 4

*Minimum Wages and Employment: A Case Study of the Fast-Food Industry in New
Jersey and Pennsylvania*, American Economic Review 84(4), 772-793.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** [Table 4](results/table4.tex) built with `vm.etable`,
  in LaTeX. Table 3 is a table of means, which `etable` does not make.

The difference-in-differences:

```python
vm.did("fte ~ state*post", data=stacked, treatment="state", post="post", cluster="sheet")
# +2.75 full-time-equivalent jobs per store in New Jersey; the paper prints 2.76
```

## Run it

With [uv](https://docs.astral.sh/uv/), which installs everything for you:

```bash
uv run replicate.py
```

Or with pip:

```bash
pip install "verimetrics>=2.1.0" pyreadr
python replicate.py
```

## How close is it?

77 of 85 published numbers match at the precision the paper prints, including the
357-store sample and regression models (i) to (iv). The other 8:

- **5 coefficients differ by 0.01.** Several are what you get by subtracting the
  printed, already rounded, means: 21.03 - 20.44 - (21.17 - 23.33) is not the
  difference of the unrounded means.
- **1 standard error differs by 0.01** (1.341, printed 1.35).
- **Model (v), with region controls,** gives 11.98 (7.42) where the paper prints
  11.91 (7.39). We have not found the reason.

## Notes

- **Not reproduced:** the standard errors of the "change in means" row, so the
  script compares only its coefficients. Clustering by store gives 1.31 for the
  difference, where the paper prints 1.36.
- **Data** is the authors' survey file as packaged in
  [iangow/lmwr](https://github.com/iangow/lmwr), downloaded from a pinned commit
  and verified by checksum. It is not redistributed here.
- This checks that the published numbers can be reproduced, not whether the
  conclusion holds. See Neumark and Wascher (2000) and the authors' reply, both in
  *American Economic Review* 90(5).
