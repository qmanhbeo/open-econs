# Angrist & Krueger (1991), Tables III to VIII

*Does Compulsory School Attendance Affect Schooling and Earnings?*, Quarterly
Journal of Economics 106(4), 979-1014.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)

Table V, column (2), men born 1930-1939:

```python
vm.iv("log_wage ~ C(year) | education ~ C(quarter):C(year)", data=men, vcov="iid")
# 0.0891 (0.0161) per year of school, as the paper prints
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

It runs 46 regressions on up to 486,926 men, which takes about 4 minutes and 4 GB of
memory.

## How close is it?

313 of 336 published numbers match at the precision the paper prints. The other 23:

- **5 missing minus signs.** Race in Table IV, column (5), and age squared in all four
  columns of Table VI. The size matches each time.
- **5 other likely misprints.** Two standard errors in Table VIII repeat or garble a
  neighbour (0.0003 for 0.0013, 0.0193 for 0.0100), an age coefficient of -0.0309
  should be -0.3099, the standard error 0.0032 is that of 0.2473 misplaced, and 0.0299
  in Table V, column (8), is 0.0290 here.
- **4 degrees of freedom in Table VIII.** The paper counts every quarter-by-state
  instrument. No black men in the sample were born in some quarters in some states, so
  14 of those instruments do not exist. The chi-squared statistics agree.
- **3 chi-squared statistics** were cut rather than rounded (178.7 is printed as 178).
- **6 numbers** differ in the last digit or two.

These readings are ours; the paper has no erratum that we know of. All printed values
were checked against a scan.

## Notes

- **City.** The data file codes its city variable 1 for men *outside* a metropolitan
  center. The paper's label is the reverse, so the script flips it.
- **Redundant instruments.** The quarter and year dummies overlap with each other and
  with age. `iv()` leaves out the instruments that add nothing, as Stata does, and the
  degrees of freedom count the rest.
- **Not reproduced:** Tables I and II.
- **Data** are the authors' census extract, downloaded from a pinned commit of
  [winsup/angrist_krueger_1991](https://github.com/winsup/angrist_krueger_1991) and
  verified by checksum; a second repository holds an identical file. It is not
  redistributed here.
- This checks that the published numbers can be reproduced, not whether the conclusion
  holds. Bound, Jaeger and Baker (1995) show that the instruments are weak, most of all
  in the models with 180 of them.
