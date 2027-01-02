60 published numbers checked: **59 match** at the printed precision, 1 differ (marked ✗).

Each cell is **verimetrics** above the published value, with standard errors in parentheses.

## Section 3.2: Poisson regression, summary(fm_pois)

| | Estimate (s.e.) |
|---|---|
| hosp | **0.164797 (0.005997)**<br>0.164797 (0.005997) |
| healthpoor | **0.248307 (0.017845)**<br>0.248307 (0.017845) |
| healthexcellent | **-0.361993 (0.030304)**<br>-0.361993 (0.030304) |
| numchron | **0.146639 (0.004580)**<br>0.146639 (0.004580) |
| gendermale | **-0.112320 (0.012945)**<br>-0.112320 (0.012945) |
| school | **0.026143 (0.001843)**<br>0.026143 (0.001843) |
| privinsyes | **0.201687 (0.016860)**<br>0.201687 (0.016860) |

## Table 2: count regression models for the NMES data

| | Poisson, ML | Poisson, sandwich | Negative binomial |
|---|---|---|---|
| (Intercept) |  |  | **0.929 (0.055)**<br>0.929 (0.055) |
| hosp | **0.165 (0.006)**<br>0.165 (0.006) | **0.165 (0.022)**<br>0.165 (0.022) | **0.218 (0.020)**<br>0.218 (0.020) |
| healthpoor | **0.248 (0.018)**<br>0.248 (0.018) | **0.248 (0.054)**<br>0.248 (0.054) | **0.305 (0.049)**<br>0.305 (0.049) |
| healthexcellent | **-0.362 (0.030)**<br>-0.362 (0.030) | **-0.362 (0.078 ✗)**<br>-0.362 (0.077) | **-0.342 (0.061)**<br>-0.342 (0.061) |
| numchron | **0.147 (0.005)**<br>0.147 (0.005) | **0.147 (0.013)**<br>0.147 (0.013) | **0.175 (0.012)**<br>0.175 (0.012) |
| gendermale | **-0.112 (0.013)**<br>-0.112 (0.013) | **-0.112 (0.035)**<br>-0.112 (0.035) | **-0.126 (0.031)**<br>-0.126 (0.031) |
| school | **0.026 (0.002)**<br>0.026 (0.002) | **0.026 (0.005)**<br>0.026 (0.005) | **0.027 (0.004)**<br>0.027 (0.004) |
| privinsyes | **0.202 (0.017)**<br>0.202 (0.017) | **0.202 (0.043)**<br>0.202 (0.043) | **0.224 (0.039)**<br>0.224 (0.039) |
| log L | **-17,971.6**<br>-17971.6 |  | **-12,170.6**<br>-12170.6 |

Poisson: maximum likelihood with model-based errors; the sandwich column uses HC1 errors where the paper uses HC0 (R `sandwich()`), see README. The Poisson intercept is not shown because `vm.poisson()` needs a fixed effect and absorbs the intercept in it. Negative binomial: NB2 (`dispersion="const"`), errors from the GLM information with theta fixed, as `summary(glm.nb())`.
