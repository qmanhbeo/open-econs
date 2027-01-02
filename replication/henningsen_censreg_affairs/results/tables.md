32 published numbers checked: **32 match** at the printed precision, 0 differ (marked ✗).

Each cell is **verimetrics** above the published value.

## summary(estResult): tobit censored at zero

| | Estimate | Std. error |
|---|---|---|
| (Intercept) | **8.17420**<br>8.17420 | **2.74145**<br>2.74145 |
| age | **-0.17933**<br>-0.17933 | **0.07909**<br>0.07909 |
| yearsmarried | **0.55414**<br>0.55414 | **0.13452**<br>0.13452 |
| religiousness | **-1.68622**<br>-1.68622 | **0.40375**<br>0.40375 |
| occupation | **0.32605**<br>0.32605 | **0.25442**<br>0.25442 |
| rating | **-2.28497**<br>-2.28497 | **0.40783**<br>0.40783 |
| logSigma | **2.10986**<br>2.10986 | **0.06710**<br>0.06710 |
| Log-likelihood | **-705.5762**<br>-705.5762 | |
| Left-censored | **451**<br>451 | |
| Uncensored | **150**<br>150 | |
| Right-censored | **0**<br>0 | |

## cbind(coef(estResult), coef(estResultMinus))

| | estResult | estResultMinus |
|---|---|---|
| (Intercept) | **8.1741974**<br>8.1741974 | **-8.1741974**<br>-8.1741974 |
| age | **-0.1793326**<br>-0.1793326 | **0.1793326**<br>0.1793326 |
| yearsmarried | **0.5541418**<br>0.5541418 | **-0.5541418**<br>-0.5541418 |
| religiousness | **-1.6862205**<br>-1.6862205 | **1.6862205**<br>1.6862205 |
| occupation | **0.3260532**<br>0.3260532 | **-0.3260532**<br>-0.3260532 |
| rating | **-2.2849727**<br>-2.2849727 | **2.2849727**<br>2.2849727 |
| logSigma | **2.1098592**<br>2.1098592 | **2.1098592**<br>2.1098592 |

Model-based (OIM) standard errors. censReg estimates log(sigma); verimetrics reports sigma, so the script prints `log_scale` and its standard error se(sigma)/sigma.

Not reproduced: the random-effects panel tobit of Section 3, which `vm.tobit()` does not offer.
