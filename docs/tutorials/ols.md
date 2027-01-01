# Tutorial: OLS regression

This tutorial fits an OLS model, inspects the output, tries the standard-error
options, and puts models side by side in a publication table. Every code block
runs as written, in order.

## 1. Setup and data

```python
import numpy as np
import pandas as pd
import verimetrics as vm

rng = np.random.default_rng(42)
n = 500
firm = rng.integers(0, 40, n)
year = rng.integers(2015, 2021, n)
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 1.5 * x1 - 0.8 * x2 + rng.normal(size=40)[firm] + rng.normal(size=n)

df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "firm": firm, "year": year})
```

## 2. Fit

```python
res = vm.ols("y ~ x1 + x2", data=df)
print(res.summary())
```

`vm.ols` is also exposed as `vm.reg`, mirroring Stata's `reg`. Standard errors
are heteroskedasticity-robust (HC1, Stata's `reg, robust`) unless you ask for
something else.

## 3. Read the result

Every verimetrics estimator returns an immutable result object with the same
interface:

```python
res.tidy()          # term, estimate, std_error, statistic, p_value, conf_low, conf_high
res.vcov()          # variance-covariance matrix (DataFrame)
res.coefficients    # named Series
res.std_errors
res.p_values
res.r_squared
res.nobs
res.vcov_type       # "HC1"
```

`tidy()` uses the same seven columns for every model, so tables from different
estimators stack with `pd.concat`. `summary()` keeps Stata's labels.

## 4. Standard errors

```python
res_iid = vm.ols("y ~ x1 + x2", data=df, vcov="iid")                 # classical (Stata's default)
res_hc3 = vm.ols("y ~ x1 + x2", data=df, vcov="HC3")                 # HC0-HC3
res_clu = vm.ols("y ~ x1 + x2", data=df, cluster="firm")             # one-way clustering
res_2w  = vm.ols("y ~ x1 + x2", data=df, cluster=["firm", "year"])   # multi-way clustering
```

For time-series or panel data with autocorrelation, use Newey-West HAC:

```python
res_hac = vm.ols("y ~ x1 + x2", data=df, vcov="HAC", lags=2, time="year")
```

With fewer than about 30 clusters, cluster-robust t-tests reject too often and
verimetrics warns. The wild cluster bootstrap gives a reliable p-value and
confidence interval, as Stata's `boottest` and R's `fwildclusterboot` do:

```python
few = df[df["firm"] < 12]
res_few = vm.ols("y ~ x1 + x2", data=few, cluster="firm")   # warns: only 12 clusters
bt = vm.boottest(res_few, "x2", data=few)
print(bt.summary())
```

## 5. Publication tables and export

```python
res_x1 = vm.ols("y ~ x1", data=df)
table = vm.etable([res_x1, res, res_clu], drop=["Intercept"])
print(table)
latex = table.to_latex(caption="Wages", label="tab:ols")   # booktabs
md = table.to_markdown()

res.export("ols_fit.json")   # full payload
res.export("ols_fit.csv")    # tidy() table
```

## 6. Parity note

Coefficients and standard errors match Stata's `reg y x1 x2` (with `robust`,
`vce(hc3)` or `vce(cluster firm)`), R's `lm` with `sandwich`, and statsmodels'
`OLS`, to 1e-6. The checks run against committed Stata and R output; see
`docs/api_stability.md`.
