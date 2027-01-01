# Applied Microeconomics Tour with open-econs

Fit six models on a synthetic firm-year panel, then check which observations
most influence the OLS coefficients. All the data are generated below. Each
section explains the model, shows its options, and links to the reference
checks where available.

[Open in Colab](https://colab.research.google.com/github/qmanhbeo/open-econs/blob/main/docs/tutorials/applied_micro_tour.ipynb) ·
[Download the notebook](applied_micro_tour.ipynb)

## Install

In Colab, run the first code cell to install the version used here. Locally,
install it in your Python environment before running the examples. This tour
uses the 2.0 API, which is on the main branch until 2.0 is on PyPI.

```bash
python -m pip install "open-econs @ git+https://github.com/qmanhbeo/open-econs"
```

```python
import numpy as np
import pandas as pd

import open_econs as oe

print("open-econs version:", oe.__version__)
```

## The dataset: one synthetic firm-year panel

We simulate a balanced panel of **30 firms observed over 6 years** (180
observations). Two covariates `x1`, `x2` drive every outcome, alongside
firm-specific and year-specific effects. From the same covariates we derive five
outcomes so each estimator answers a realistic question on the *same* data:

| Column    | Type                         | Used by |
|-----------|------------------------------|---------|
| `y`       | continuous                   | OLS, two-way FE, DFBETAS |
| `y_count` | non-negative count           | Poisson / PPML |
| `y_od`    | over-dispersed count         | Negative binomial |
| `y_cens`  | left-censored at 0           | Tobit |
| `y_ord`   | ordered, 3 levels (0, 1, 2)  | Ordered logit |

```python
rng = np.random.default_rng(2024)
n_firm = 30
n_year = 6
n = n_firm * n_year

firm = np.repeat(np.arange(n_firm), n_year)
year = np.tile(np.arange(n_year), n_firm)

x1 = rng.normal(0, 1, n)
x2 = rng.normal(0, 1, n)

# firm- and year-specific effects
fe_firm = np.repeat(rng.normal(0, 1.0, n_firm), n_year)
fe_year = np.tile(rng.normal(0, 0.5, n_year), n_firm)

# 1) continuous outcome (OLS / FE / diagnostics)
y = 1.5 * x1 - 0.8 * x2 + fe_firm + fe_year + rng.normal(0, 0.5, n)

# 2) count outcome (Poisson / PPML)
mu = np.exp(0.6 * x1 - 0.3 * x2 + 0.5 * fe_firm + 0.5 * fe_year)
y_count = rng.poisson(mu)

# 3) over-dispersed count (negative binomial, alpha = 1.0)
alpha = 1.0
mean_count = np.exp(0.5 * x1 - 0.3 * x2)
y_od = rng.negative_binomial(n=1.0 / alpha, p=1.0 / (1.0 + alpha * mean_count))

# 4) left-censored outcome at 0 (Tobit)
latent = 1.2 * x1 - 0.7 * x2 + rng.normal(0, 1, n)
y_cens = np.maximum(0.0, latent)

# 5) ordered outcome, 3 levels 0/1/2 (ordered logit)
score = 1.0 * x1 - 0.5 * x2 + rng.normal(0, 1, n)
y_ord = np.digitize(score, bins=[-0.8, 0.8]).astype(int)

df = pd.DataFrame({
    "firm": firm, "year": year, "x1": x1, "x2": x2,
    "y": y, "y_count": y_count, "y_od": y_od,
    "y_cens": y_cens, "y_ord": y_ord,
})
df.head()
```

## 1. OLS and two-way fixed effects

**Question.** How do `x1` and `x2` move a continuous outcome `y`, and does the
answer survive absorbing unobserved firm and year heterogeneity?

We start with pooled OLS using heteroskedasticity-robust (HC1) standard errors,
the default, then cluster by firm, then move to a two-way fixed-effects model
that absorbs firm and year effects.

**Key options**

- `vcov="HC1"` — heteroskedasticity-robust (Stata's `, robust`; the default).
  `vcov="iid"` gives classical standard errors.
- `cluster="firm"` — one-way cluster-robust SEs.
- `entity="firm", time="year"` absorbs firm and year effects.
  `fixed_effects=["firm", "year"]` specifies those same effects.
  `cluster="firm"` sets one-way clustering separately.

```python
ols_robust = oe.ols("y ~ x1 + x2", data=df, vcov="HC1")
print(ols_robust.summary())
```

```python
ols_cluster = oe.ols("y ~ x1 + x2", data=df, cluster="firm")
print(ols_cluster.summary())
```

```python
fe_model = oe.fe(
    "y ~ x1 + x2", data=df, entity="firm", time="year", vcov="iid",
)
print(fe_model.summary())
print("\nFE slope estimates:")
print(fe_model.coefficients)
```

```python
fe_cluster = oe.fe(
    "y ~ x1 + x2", data=df, fixed_effects=["firm", "year"], cluster="firm",
)
print(fe_cluster.summary())
```

**Reference checks.** The [OLS fixtures](https://github.com/qmanhbeo/open-econs/blob/main/tests/stata/tests/test_stata_ols.py)
check standard errors against Stata `regress` with `vce(robust)` and
`vce(cluster firm)`. The [two-way FE fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/stata/tests/test_stata_panel.py)
checks slopes and conventional standard errors against
`xtreg y x1 x2 i.year, fe` after `xtset firm year`. For the clustered example,
the corresponding Stata setup adds `vce(cluster firm)` and the R formula is
`fixest::feols(y ~ x1 + x2 | firm + year, data = df, vcov = ~firm)`.
Small-sample conventions can affect clustered standard errors.

## 2. Poisson / PPML with fixed effects

**Question.** For a non-negative **count** outcome `y_count`, what are the
semi-elasticities of `x1` and `x2`, net of firm and year effects?

`oe.poisson` estimates Poisson pseudo-maximum-likelihood (PPML) and takes
fixed effects through `fixed_effects=` or `entity=` and `time=`. Standard errors
follow Stata's `ppmlhdfe` by default; `convention="r"` gives R fixest's
small-sample factors instead. The switch changes standard errors, not the
coefficients.

**Key options**

- `fixed_effects=["firm", "year"]` — absorbed high-dimensional fixed effects.
- `vcov="HC1"` — robust SEs; `cluster="firm"` — cluster-robust.
- `convention="r"` — R fixest small-sample factors (default `"stata"`).
- `.irr()` — incidence-rate ratios (exponentiated coefficients).

```python
pois_hc1 = oe.poisson(
    "y_count ~ x1 + x2", data=df, fixed_effects=["firm", "year"], vcov="HC1",
)
print(pois_hc1.summary())
```

```python
pois_clust = oe.poisson("y_count ~ x1 + x2", data=df,
                         fixed_effects=["firm", "year"],
                         cluster="firm")
print(pois_clust.summary())
print("\nIncidence-rate ratios:")
print(pois_clust.irr())
```

**Reference checks.** The [Stata PPML fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/stata/tests/test_stata_poisson.py)
compares coefficients and unclustered and clustered standard errors with
`ppmlhdfe` with the default `convention="stata"`. The [R fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/r/tests/test_r_poisson.py)
checks `fixest::fepois` with `convention="r"`. A firm-clustered R specification
sets `vcov = ~firm`.

## 3. Negative binomial regression

**Question.** The count outcome is **over-dispersed** (variance far exceeds the
mean). What are the coefficients once we model that extra dispersion?

`oe.nbreg` fits the negative binomial. The `dispersion` option selects the
variance parameterization:

- `"const"` — NB2, `Var = mu + alpha*mu^2` (the common default),
- `"mean"` — NB1, `Var = mu*(1 + alpha)`,
- `"const_stata"` — reproduces Stata's `nbreg, dispersion(constant)` MLE
  (pooled only).

`.alpha()` returns the estimated over-dispersion and `.theta()` its reciprocal.

**Key options**

- `dispersion="const_stata"` — Stata constant-dispersion parameterization.
- `vcov="HC1"` — robust SEs (the default); `cluster="firm"` — cluster-robust.

```python
nb_stata = oe.nbreg("y_od ~ x1 + x2", data=df, dispersion="const_stata")
print(nb_stata.summary())
print("alpha:", nb_stata.alpha(), " theta (1/alpha):", nb_stata.theta())
```

```python
nb_clust = oe.nbreg("y_od ~ x1 + x2", data=df,
                     dispersion="const", cluster="firm")
print(nb_clust.summary())
```

**Reference checks.** The [Stata fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/stata/tests/test_stata_nbreg.py)
checks a slope for the pooled `dispersion="const_stata"` fit against
`nbreg y_od x1 x2, dispersion(constant)`. The [R fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/r/tests/test_r_nbreg.py)
checks the NB2 parameterization against `MASS::glm.nb` for pooled fits and
`fixest::fenegbin` for fixed effects.

## 4. Tobit (censored normal)

**Question.** The outcome `y_cens` is **left-censored at 0** (values pile up at
the limit). What is the effect of `x1`, `x2` on the latent variable, correcting
for censoring?

`oe.tobit` estimates the censored-normal MLE. Censoring points are set with
`left=` / `right=`. The scale parameter is exposed as `.sigma`.

**Key options**

- `left=0` — left-censoring limit (Stata `ll(0)`).
- `vcov="iid"` — observed-information (OIM) SEs, Stata's default; `"HC1"` —
  robust (the open-econs default).
- `cluster="firm"` — cluster-robust (CRV1) SEs.

```python
tobit_oim = oe.tobit("y_cens ~ x1 + x2", data=df, left=0, vcov="iid")
print(tobit_oim.summary())
print("sigma (scale):", tobit_oim.sigma)
```

```python
tobit_hc1 = oe.tobit("y_cens ~ x1 + x2", data=df, left=0, vcov="HC1")
print(tobit_hc1.summary())
```

```python
tobit_clust = oe.tobit("y_cens ~ x1 + x2", data=df, left=0, cluster="firm")
print(tobit_clust.summary())
```

**Reference checks.** The [Stata Tobit fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/stata/tests/test_stata_tobit.py)
covers conventional, robust, and clustered standard errors for left-censored
fits. The [R fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/r/tests/test_r_tobit.py)
checks coefficients, scale, and conventional standard errors against
`AER::tobit`. The Stata censoring option is `ll(0)`.

## 5. Ordered logit

**Question.** The outcome `y_ord` is **ordered with three levels** (0 < 1 < 2).
How do `x1`, `x2` shift the odds of being in a higher category?

`oe.ologit` fits the proportional-odds ordered logit. The dependent variable
must be integer-coded with at least three levels. The estimated thresholds are
exposed via `.cutpoints`.

**Key options**

- `vcov="iid"` — OIM SEs; `"HC1"` — robust (the default).
- `.cutpoints` — estimated category thresholds.

```python
ologit_oim = oe.ologit("y_ord ~ x1 + x2", data=df, vcov="iid")
print(ologit_oim.summary())
print("cutpoints:", dict(ologit_oim.cutpoints))
```

```python
ologit_hc1 = oe.ologit("y_ord ~ x1 + x2", data=df, vcov="HC1")
print(ologit_hc1.summary())
```

**Reference checks.** The [Stata fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/stata/tests/test_stata_ordered.py)
checks coefficients and thresholds against `ologit`, along with conventional and
robust standard errors. The [R fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/r/tests/test_r_ordered.py)
checks log likelihood and conventional standard errors against
`MASS::polr(..., method="logistic")`. The documented coefficient and
threshold differences between the Stata and R fits are tracked in the
[ordered response methodology](https://github.com/qmanhbeo/open-econs/blob/main/methodology/limited/ordered.md).

## 6. Influence diagnostics: DFBETAS

**Question.** Which observations most influence the OLS slope estimates?

DFBETAS measure how much each coefficient shifts when a single observation
is dropped, scaled by the leave-one-out residual variation and the
coefficient's design-based scale. Inspect the observations flagged below
before deciding whether they warrant a sensitivity analysis.

```python
fit = oe.ols("y ~ x1 + x2", data=df, vcov="HC1")
d = fit.dfbetas(backend="stata_r")
d.head()
```

```python
threshold = 2 / np.sqrt(len(df))
mask = (d.abs() > threshold).any(axis=1)
print(f"Observations with |DFBETAS| > {threshold:.2f} (screening threshold):")
print(d.index[mask].tolist())
```

**Reference check.** The [R fixture](https://github.com/qmanhbeo/open-econs/blob/main/tests/r/tests/test_r_diagnostics.py)
compares standardized values from `backend="stata_r"` with `stats::dfbetas`.

## Recap

Use `.summary()` for a readable model report and `.tidy()` for the coefficient
table. Call `.export("coefficients.csv")` to save the table, and `oe.etable()`
to put several models side by side:

```python
print(oe.etable({"OLS": ols_robust, "FE": fe_cluster, "Tobit": tobit_hc1},
                keep=["x1", "x2"]))
```

**Next steps.** See the [tutorials index](README.md) for OLS, FE, IV, DiD, RDD,
PSM, and synthetic-control walkthroughs, and the migration guides
([Stata](../migrating_from_stata.md) / [R](../migrating_from_r.md)).
