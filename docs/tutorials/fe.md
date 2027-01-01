# Tutorial: Fixed-effects (panel) regression

This tutorial fits panel models with `oe.fe()` and `PanelContext`. Every code
block runs as written, in order.

## 1. Setup and panel data

```python
import numpy as np
import pandas as pd
import verimetrics as oe

rng = np.random.default_rng(0)
n_firm, n_year = 100, 10
firm = np.repeat(np.arange(n_firm), n_year)
year = np.tile(np.arange(n_year), n_firm)
alpha = rng.normal(scale=2.0, size=n_firm)            # firm fixed effect
x = rng.normal(size=n_firm * n_year) + 0.3 * alpha[firm]
z = rng.normal(size=n_firm * n_year)
y = 1.2 * x + alpha[firm] + rng.normal(size=n_firm * n_year)

df = pd.DataFrame({"firm": firm, "year": year, "x": x, "z": z, "y": y})
```

## 2. Fit fixed effects

```python
res = oe.fe("y ~ x", data=df, entity="firm")                     # firm fixed effects
res_2w = oe.fe("y ~ x", data=df, fixed_effects=["firm", "year"])  # firm and year
print(res.summary())
```

`fe()` absorbs the fixed effects (the within transform, computed by pyfixest).
Standard errors are clustered on the entity by default, as Stata's
`xtreg, fe vce(robust)`.

`PanelContext` holds the panel structure once, so later calls need only the
formula:

```python
ctx = oe.PanelContext(df, entity="firm", time="year")
res_ctx = ctx.fe("y ~ x")
```

## 3. Standard errors

```python
res_iid = ctx.fe("y ~ x", vcov="iid")                     # classical
res_tw = oe.fe("y ~ x", data=df, entity="firm", cluster=["firm", "year"])   # two-way clustering
res_dk = ctx.driscoll_kraay("y ~ x", lags=2)              # Driscoll-Kraay (panel HAC)
```

A regressor that the fixed effects absorb (here, a firm-level constant) is
omitted with a warning, as Stata and R do, and listed in `result.omitted`:

```python
df["firm_size"] = alpha[firm]                     # constant within firm
res_om = oe.fe("y ~ x + firm_size", data=df, entity="firm")
res_om.omitted                                    # ('firm_size',)
```

## 4. Other panel estimators through the same context

```python
fe_res = ctx.fe("y ~ x", vcov="iid")
re_res = ctx.re("y ~ x")               # random effects (GLS)
fd_res = ctx.diff("y ~ x")             # first differences
h = ctx.hausman(fe_res, re_res)        # Hausman test: FE vs RE
print(h.summary())
```

Dynamic panels (`ctx.abond`, Arellano-Bond GMM) and linear GMM (`ctx.gmm`)
take the same context; see their docstrings.

## 5. Parity note

`fe()` matches Stata's `xtreg y x, fe` (and `reghdfe` for several fixed
effects) and R's `fixest::feols(y ~ x | firm)` to 1e-6; cluster-robust standard
errors match `xtreg, fe vce(cluster firm)`. Driscoll-Kraay standard errors match
linearmodels' `PanelOLS` kernel covariance and statsmodels' `cov_nw_groupsum`
(which statsmodels checked against Stata's `xtscc`); there is no direct Stata
or R fixture for them yet.
