# Angrist & Lavy (1999), Tables II to VI

*Using Maimonides' Rule to Estimate the Effect of Class Size on Scholastic
Achievement*, Quarterly Journal of Economics 114(2), 533-575.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)

Table IV, column (2), fifth-grade reading:

```python
vm.iv("reading ~ pd + enrollment | size ~ rule", data=df, vcov="iid", convention="r")
# -0.275 points per extra pupil, as the paper prints
```

## Run it

With [uv](https://docs.astral.sh/uv/), which installs everything for you:

```bash
uv run replicate.py
```

Or with pip:

```bash
pip install "verimetrics>=2.3.0"
python replicate.py
```

## How close is it?

524 of 564 published numbers match at the precision the paper prints. The other 40:

- **37 standard errors** differ in the last digit or two, by 0.5% in the middle case.
  Most are in Table VI. They follow the Moulton correction of the Stata program the
  authors posted in 2007; the 1999 program probably differed slightly.
- **1 coefficient has the opposite sign:** enrollment in Table V, column (8), is 0.020
  here and -.020 in print. Its neighbours, and the reduced form in Table III, suggest a
  misprint.
- **1 R-squared and 1 root MSE** differ in the last digit.

## One data point we had to choose

One fifth-grade class (school 21194, class 3) has average scores of 187.6 and 181.2
out of 100. Only 5 pupils are recorded, and the file marks its scores as imputed: they
were backed out from the school's average and its other two classes.

The authors' 2007 program subtracts 100. With that, 482 numbers match, and most of the
fifth-grade estimates are off in the third digit. With the school's own average, 73 in
reading and 69 in math, 524 match. We infer that the published tables used those
values. The paper does not say so.

## Notes

- **Not reproduced:** Table I (descriptive statistics), Table VII, and the third-grade
  results in Table VIII.
- **Data and programs** are the authors'. The data is downloaded from a pinned commit of
  [dipikagawande/Maimonides-IV](https://github.com/dipikagawande/Maimonides-IV) and
  verified by checksum; three other repositories hold identical files. It is not
  redistributed here.
- This checks that the published numbers can be reproduced, not whether the conclusion
  holds. Angrist, Lavy, Leder-Luis and Shany (2019), *Maimonides' Rule Redux*, find no
  effect of class size in newer data.
