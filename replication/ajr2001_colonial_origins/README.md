# Acemoglu, Johnson & Robinson (2001), Table 4

*The Colonial Origins of Comparative Development: An Empirical Investigation*,
American Economic Review 91(5), 1369-1401.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/table4.md](results/table4.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** Table 4 built with `vm.etable`, in LaTeX, one file per
  panel: [A](results/table4_panel_a.tex), [B](results/table4_panel_b.tex),
  [C](results/table4_panel_c.tex)

The paper's main estimate is one line:

```python
vm.iv("logpgp95 ~ 1 | avexpr ~ logem4", data=df, vcov="iid", convention="r")
# 0.94 (0.16), as published
```

## Run it

With [uv](https://docs.astral.sh/uv/), which installs verimetrics for you:

```bash
uv run replicate.py
```

Or with pip:

```bash
pip install "verimetrics>=2.0.2"
python replicate.py
```

## How close is it?

Of 112 published numbers:

- **102 match** at the precision the paper prints.
- **8 match after coarser rounding.** The paper prints some values of 1 or more
  to two digits with a zero added, such as -1.20 for -1.21.
- **2 differ by 0.01**, both in the first stage: the Asia standard error in
  column 7 (0.498, printed 0.49) and R-squared in column 9 (0.287, printed
  0.28). statsmodels gives the same values as verimetrics, and dropping the last
  digits instead of rounding would give the printed ones.

## Notes

- **Standard errors** are the conventional (non-robust) ones, with the N-K
  correction. That is `convention="r"`; the verimetrics default follows Stata's
  `ivregress`, which divides by N and gives 0.15 rather than 0.16 in column 1.
- **Data** is the authors' `maketable4.dta`, downloaded from a pinned commit of
  [QuantEcon's public copy](https://github.com/QuantEcon/lecture-python) and
  verified by checksum. It is not redistributed here.
- **Not replicated:** the other tables. Table 2 was tried and does not fully
  match: the public file gives 111 countries in column 1 where the paper prints
  110, and several continent dummies differ.
- This checks that the published regressions can be reproduced, not whether the
  paper's argument holds. For a critique of the mortality data, see Albouy (2012),
  *American Economic Review* 102(6), and the authors' reply in the same issue.
