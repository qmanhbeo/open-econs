# Quickstart for Stata users

Your first regression in Python in five minutes. Each step shows the Stata
command you know and the verimetrics call that does the same job. The
estimators are checked against Stata and R in every test run; the
[parity page](../parity.md) lists every comparison and its tolerance.

## 1. Install

```bash
pip install verimetrics
```

You need Python 3.10 or newer. If you use Jupyter or VS Code, run the code
below in a notebook; a plain `python` session works too.

## 2. Load your data

`use mydata.dta` becomes `pd.read_stata("mydata.dta")`, and
`import delimited mydata.csv` becomes `pd.read_csv("mydata.csv")`.
This quickstart makes a small wage dataset instead, so it runs anywhere:

```python
import numpy as np
import pandas as pd
import verimetrics as vm

rng = np.random.default_rng(42)
n = 500
df = pd.DataFrame({
    "firm": rng.integers(1, 41, n),
    "educ": rng.integers(8, 21, n),
    "exper": rng.integers(0, 31, n),
    "female": rng.integers(0, 2, n),
})
df["wage"] = (2 + 0.6 * df["educ"] + 0.2 * df["exper"] - 1.1 * df["female"]
              + rng.normal(0, 2, n))
```

## 3. Your first regression

| Stata | verimetrics |
| --- | --- |
| `regress wage educ exper female, robust` | `vm.ols("wage ~ educ + exper + female", data=df)` |

```python
m = vm.ols("wage ~ educ + exper + female", data=df)
print(m.summary())
```

The coefficient table has Stata's columns (`Coef`, `Std Err`, `t`,
`P>|t|` and the 95% interval), followed by the fit statistics and a few
standard diagnostics. Standard errors are robust (HC1, Stata's
`, robust`) by default. For Stata's plain `regress`, pass `vcov="iid"`.

## 4. The options you use every day

| Stata | verimetrics |
| --- | --- |
| `regress y x` | `vm.ols("y ~ x", data=df, vcov="iid")` |
| `, vce(cluster firm)` | `cluster="firm"` |
| `, vce(hc3)` | `vcov="HC3"` |
| `i.female` | `C(female)` |
| `c.educ#c.exper` | `educ:exper` (or `educ*exper` for both main effects and the interaction) |
| `if female == 1` | `data=df[df["female"] == 1]` |
| `xtreg y x, fe vce(cluster firm)` | `vm.fe("y ~ x", data=df, entity="firm")` |
| `reghdfe y x, absorb(firm year)` | `vm.fe("y ~ x", data=df, fixed_effects=["firm", "year"])` |
| `logit y x` | `vm.logit("y ~ x", data=df, vcov="iid")` |

```python
clustered = vm.ols("wage ~ educ + exper + C(female)", data=df, cluster="firm")
interacted = vm.ols("wage ~ educ * exper + female", data=df)
```

With fewer than 30 clusters verimetrics warns, as the literature advises;
`vm.boottest(clustered, "educ", data=df)` gives the wild cluster bootstrap
p-value (Stata's `boottest educ`).

## 5. After the regression

| Stata | verimetrics |
| --- | --- |
| `test educ = exper` | `m.f_test("educ = exper")` |
| `predict yhat` | `df["yhat"] = m.fitted_values` |
| `predict yhat` on new data | `m.predict(newdata)` |
| `e(b)`, `e(V)` | `m.coefficients`, `m.vcov()` |
| `estimates table` / `esttab` | `vm.etable([m1, m2])` |

```python
f = m.f_test("educ = exper")   # F and p-value, as Stata's test
print(f.fvalue, f.pvalue)
df["yhat"] = m.fitted_values

table = m.tidy()   # one row per coefficient, ready for pandas
print(table)
```

`tidy()` returns a pandas table with the columns `term`, `estimate`,
`std_error`, `statistic`, `p_value`, `conf_low` and `conf_high`.

## 6. A regression table for your paper

```python
print(vm.etable(
    {"OLS": vm.ols("wage ~ educ", data=df),
     "Controls": m,
     "Clustered": clustered},
    keep=["educ", "exper"],
))
```

The table shows stars, standard errors in parentheses, the number of
observations, R² and the standard-error type. `.to_latex()` writes it for
LaTeX (booktabs), and `.to_markdown()` and `.to_html()` are there too.

## Where next

- [Stata cheat sheet](../migrating_from_stata.md): `ivregress`, `xtabond2`,
  `csdid`, `rdrobust`, `ppmlhdfe`, `synth` and more.
- [Tutorials](README.md): OLS, fixed effects, IV, difference-in-differences,
  regression discontinuity, matching and synthetic control.
- [Parity with Stata and R](../parity.md): what is checked, against which
  command, and to what tolerance.
