24 published numbers checked: **24 match** at the printed precision, 0 differ (marked ✗).

Each cell is **verimetrics** above the published value.

## summary(fm1): rating ~ temp + contact, logit link

| | Estimate | Std. Error |
|---|---|---|
| tempwarm | **2.5031**<br>2.5031 | **0.5287**<br>0.5287 |
| contactyes | **1.5278**<br>1.5278 | **0.4766**<br>0.4766 |
| 1|2 | **-1.3444**<br>-1.3444 | **0.5171**<br>0.5171 |
| 2|3 | **1.2508**<br>1.2508 | **0.4379**<br>0.4379 |
| 3|4 | **3.4669**<br>3.4669 | **0.5978**<br>0.5978 |
| 4|5 | **5.0064**<br>5.0064 | **0.7309**<br>0.7309 |

## Fit statistics and tests, Section 4.1

| | Value |
|---|---|
| fm1 log-likelihood | **-86.492**<br>-86.492 |
| fm1 AIC | **184.98**<br>184.98 |
| fm2 (temp only) log-likelihood | **-92.013**<br>-92.013 |
| fm2 AIC | **194.03**<br>194.03 |
| contact-only model AIC | **209.91**<br>209.91 |
| fm0 (thresholds only) AIC | **215.44**<br>215.44 |
| anova(fm2, fm1) LR statistic | **11.043**<br>11.043 |
| drop1: LR statistic for temp | **26.928**<br>26.928 |
| add1: LR statistic for temp | **23.4113**<br>23.4113 |
| add1: LR statistic for contact | **7.5263**<br>7.5263 |
| Type III Wald chi-square, temp | **22.417**<br>22.417 |
| Type III Wald chi-square, contact | **10.275**<br>10.275 |

Thresholds are verimetrics' cutpoints (same sign as `clm`'s), with standard errors from `vcov()`. AIC counts slopes and cutpoints. The likelihood-ratio statistics are twice the difference in log-likelihoods, and the Wald chi-squares are squared z statistics, as `anova`, `drop1` and `add1` compute them for one-parameter terms.

Not reproduced: partial proportional odds, scale effects, the flexible and complementary log-log links, profile-likelihood intervals and the soup examples, which `vm.ologit()` does not offer.
