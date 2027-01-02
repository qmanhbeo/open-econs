40 published numbers checked: **40 match** at the printed precision, 0 differ (marked ✗).

Each cell is **verimetrics** above the published value.

## summary(res_sa20, agg = "att")

| | Estimate | Std. Error |
|---|---|---|
| x1 | **0.994678**<br>0.994678 | **0.018823**<br>0.018823 |
| ATT | **-1.133749**<br>-1.133749 | **0.194764**<br>0.194764 |
| Observations | **950**<br>950 | |
| Adj. R2 | **0.887984**<br>0.887984 | |

## head(etable(res_sa20, agg = FALSE), 20)

| Cell | Estimate | Std. Error |
|---|---|---|
| year = -9 x cohort = 10 | **0.3518**<br>0.3518 | **0.6829**<br>0.6829 |
| year = -8 x cohort = 9 | **0.0339**<br>0.0339 | **0.6826**<br>0.6826 |
| year = -8 x cohort = 10 | **-0.1919**<br>-0.1919 | **0.6818**<br>0.6818 |
| year = -7 x cohort = 8 | **-0.5894**<br>-0.5894 | **0.6818**<br>0.6818 |
| year = -7 x cohort = 9 | **0.8730**<br>0.8730 | **0.6836**<br>0.6836 |
| year = -7 x cohort = 10 | **0.0195**<br>0.0195 | **0.6822**<br>0.6822 |
| year = -6 x cohort = 7 | **-0.0421**<br>-0.0421 | **0.6819**<br>0.6819 |
| year = -6 x cohort = 8 | **-0.6576**<br>-0.6576 | **0.6820**<br>0.6820 |
| year = -6 x cohort = 9 | **0.8777**<br>0.8777 | **0.6826**<br>0.6826 |
| year = -6 x cohort = 10 | **-0.4036**<br>-0.4036 | **0.6819**<br>0.6819 |
| year = -5 x cohort = 6 | **-0.6580**<br>-0.6580 | **0.6821**<br>0.6821 |
| year = -5 x cohort = 7 | **-0.3170**<br>-0.3170 | **0.6832**<br>0.6832 |
| year = -5 x cohort = 8 | **-0.2382**<br>-0.2382 | **0.6820**<br>0.6820 |
| year = -5 x cohort = 9 | **0.3015**<br>0.3015 | **0.6841**<br>0.6841 |
| year = -5 x cohort = 10 | **-0.5648**<br>-0.5648 | **0.6818**<br>0.6818 |
| year = -4 x cohort = 5 | **-0.9835**<br>-0.9835 | **0.6819**<br>0.6819 |
| year = -4 x cohort = 6 | **0.3604**<br>0.3604 | **0.6824**<br>0.6824 |

IID standard errors, as printed in the walkthrough. Observations are the rows of the data: every row is in the estimation sample here.

Not reproduced: the RMSE and within R-squared, which `did_sa()` does not report, and the naive two-way fixed effects event study.
