# Paper replications

Published papers, replicated with verimetrics. Each folder has one Python file
that downloads the data, runs the paper's regressions and compares every number
with the printed one. The results are committed, so you can read them without
running anything.

| Paper | What is replicated | Method | Result |
|---|---|---|---|
| [Acemoglu, Johnson & Robinson (2001)](ajr2001_colonial_origins/), *The Colonial Origins of Comparative Development* | Table 4, all 27 regressions | 2SLS, OLS | [112 numbers checked: 102 match, 8 more after the paper's coarser rounding, 2 differ by 0.01](ajr2001_colonial_origins/results/table4.md) |
| [Acemoglu, Naidu, Restrepo & Robinson (2019)](anrr2019_democracy_growth/), *Democracy Does Cause Growth* | Table 2, columns 1 to 8 | Fixed effects, Arellano-Bond GMM | [130 numbers checked: all match](anrr2019_democracy_growth/results/tables.md) |
| [Angrist & Krueger (1991)](ak1991_quarter_of_birth/), *Does Compulsory School Attendance Affect Schooling and Earnings?* | Tables III to VIII, all 46 regressions | 2SLS with up to 180 instruments, OLS | [336 numbers checked: 313 match, 10 likely misprints, 13 small differences](ak1991_quarter_of_birth/results/tables.md) |
| [Angrist & Lavy (1999)](al1999_maimonides_rule/), *Using Maimonides' Rule* | Tables II to VI, all 72 regressions | 2SLS, OLS | [564 numbers checked: 524 match, 40 differ slightly](al1999_maimonides_rule/results/tables.md) |
| [Roodman (2009)](roodman2009_xtabond2/), *How to Do xtabond2*, on the data of Arellano & Bond (1991) | All printed regressions but one | OLS, 2SLS, difference and system GMM | [147 numbers checked: 146 match, 1 reflects a since-fixed Stata bug](roodman2009_xtabond2/results/tables.md) |
| [Autor, Dorn & Hanson (2013)](adh2013_china_syndrome/), *The China Syndrome* | Table 3, all six columns | Weighted 2SLS, clustered errors | [60 numbers checked: all match](adh2013_china_syndrome/results/tables.md) |
| [Card & Krueger (1994)](ck1994_minimum_wages/), *Minimum Wages and Employment* | Tables 3 and 4 | Difference-in-differences, OLS | [85 numbers checked: 77 match, 8 differ in the last digits](ck1994_minimum_wages/results/tables.md) |
| [Dehejia & Wahba (1999)](dw1999_training_programs/), *Causal Effects in Nonexperimental Studies* | Table 3, regression columns only | OLS | [12 numbers checked: 11 match, 1 differs in the last digit](dw1999_training_programs/results/tables.md) |

## Bugs these replications found

Comparing with published tables is also a test of verimetrics. So far it has
led to fixes in `iv`, `gmm`, `abond`, `ols`, `fe`, `psm`, `mlogit` and `tobit`; the
[changelog](../CHANGELOG.md) has the details.
