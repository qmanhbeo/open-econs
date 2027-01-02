# Tutorial: Instrumental variables (2SLS)

This tutorial fits a two-stage least-squares IV model with `vm.iv()`. Every
code block runs as written, in order.

## 1. Setup with endogeneity

```python
import numpy as np
import pandas as pd
import verimetrics as vm

rng = np.random.default_rng(1)
n = 600
z1 = rng.normal(size=n)                      # instruments
z2 = rng.normal(size=n)
w = rng.normal(size=n)                       # exogenous control
u = rng.normal(size=n)
x = 0.6 * z1 + 0.4 * z2 + 0.5 * u + rng.normal(size=n)   # endogenous: correlated with u
y = 2.0 * x + 0.5 * w + u

df = pd.DataFrame({"y": y, "x": x, "w": w, "z1": z1, "z2": z2})
```

## 2. Fit 2SLS

The formula has three parts: `y ~ exog | endog ~ instruments`. Left of `|` are
the exogenous regressors (with the intercept), then the endogenous regressors,
then, after the second `~`, the excluded instruments.

```python
res = vm.iv("y ~ 1 | x ~ z1", data=df)          # intercept + endogenous x, instrumented by z1
print(res.summary())

res2 = vm.iv("y ~ w | x ~ z1 + z2", data=df)    # control w, two instruments (overidentified)
```

> The old two-part syntax `y ~ x | z`, which treated every regressor as
> endogenous, was removed in 2.0 and now raises an error. Write `y ~ 1 | x ~ z`.

## 3. Inference and diagnostics

```python
res2.tidy()
res2.vcov()
res2.first_stage()          # first-stage F statistic for each endogenous regressor
res2.cragg_donald_stat      # weak-instrument test (Cragg-Donald Wald F)
res2.hansen_j_stat          # overidentification test (Sargan)
```

Standard errors are heteroskedasticity-robust by default (Stata's
`ivregress 2sls, vce(robust)`). Pass `vcov="iid"` for the classical ones,
`cluster="<col>"` for cluster-robust, or `vcov="HAC", lags=..., time=...` for
Newey-West. `convention="r"` uses R's small-sample scaling (`AER::ivreg` with
`sandwich`) instead of Stata's.

```python
res_iid = vm.iv("y ~ w | x ~ z1 + z2", data=df, vcov="iid")
res_r = vm.iv("y ~ w | x ~ z1 + z2", data=df, convention="r")
```

## 4. Overidentification

With more instruments than endogenous regressors, the Sargan test of the
overidentifying restrictions is reported. A small p-value suggests that at least one
instrument is invalid. It assumes homoskedastic errors whatever `vcov` is; for
Hansen's J, which does not, use `vm.gmm(...).hansen_j`.

Instruments that add nothing to the others, such as one of a full set of dummies, are
left out with a warning.

## 5. Parity note

Coefficients and standard errors match Stata's
`ivregress 2sls y w (x = z1 z2)` and R's `AER::ivreg(y ~ x + w | w + z1 + z2)`
to 1e-6; `vcov="HAC"` matches `ivregress, vce(hac ...)`.
