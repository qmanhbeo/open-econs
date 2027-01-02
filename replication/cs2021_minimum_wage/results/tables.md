16 published numbers checked: **16 match** at the printed precision, 0 differ (marked ✗).

Each cell is **verimetrics** above the published value. The README's standard errors come from R's multiplier bootstrap (random, 999 draws), so they are shown beside verimetrics' analytic standard errors but not compared.

## Group-time average treatment effects, summary(out)

| | ATT | Standard error (not compared) |
|---|---|---|
| cohort 2004, year 2004 | **-0.0105**<br>-0.0105 | **0.0233**<br>0.0246 |
| cohort 2004, year 2005 | **-0.0704**<br>-0.0704 | **0.0310**<br>0.0332 |
| cohort 2004, year 2006 | **-0.1373**<br>-0.1373 | **0.0364**<br>0.0397 |
| cohort 2004, year 2007 | **-0.1008**<br>-0.1008 | **0.0344**<br>0.0357 |
| cohort 2006, year 2006 | **-0.0046**<br>-0.0046 | **0.0178**<br>0.0179 |
| cohort 2006, year 2007 | **-0.0412**<br>-0.0412 | **0.0202**<br>0.0192 |
| cohort 2007, year 2007 | **-0.0261**<br>-0.0261 | **0.0167**<br>0.0170 |

## Event study, aggte(out, type = "dynamic")

| | ATT | Standard error (not compared) |
|---|---|---|
| overall | **-0.0772**<br>-0.0772 | **0.0200**<br>0.0219 |
| event time 0 | **-0.0199**<br>-0.0199 | **0.0118**<br>0.0123 |
| event time 1 | **-0.0510**<br>-0.0510 | **0.0169**<br>0.0167 |
| event time 2 | **-0.1373**<br>-0.1373 | **0.0364**<br>0.0413 |
| event time 3 | **-0.1008**<br>-0.1008 | **0.0344**<br>0.0351 |

## Group effects, aggte(out, type = "group")

| | ATT | Standard error (not compared) |
|---|---|---|
| overall | **-0.031**<br>-0.031 | **0.0124**<br>0.0126 |
| cohort 2004 | **-0.0797**<br>-0.0797 | **0.0264**<br>0.0291 |
| cohort 2006 | **-0.0229**<br>-0.0229 | **0.0167**<br>0.0176 |
| cohort 2007 | **-0.0261**<br>-0.0261 | **0.0167**<br>0.0175 |

Not reproduced: the README's pre-treatment cells and negative event times, which `vm.did_cs()` does not report, and its pre-test p-value.
