# verimetrics

[![PyPI version](https://img.shields.io/pypi/v/verimetrics?color=blue)](https://pypi.org/project/verimetrics/)
[![Python versions](https://img.shields.io/pypi/pyversions/verimetrics)](https://pypi.org/project/verimetrics/)
[![CI](https://github.com/qmanhbeo/verimetrics/actions/workflows/ci.yml/badge.svg)](https://github.com/qmanhbeo/verimetrics/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/qmanhbeo/verimetrics)](https://github.com/qmanhbeo/verimetrics/blob/main/LICENSE)
[![Downloads](https://img.shields.io/pypi/dm/verimetrics)](https://pypi.org/project/verimetrics/)

**verimetrics is a Python library for empirical economics and causal inference
that reproduces Stata and R results to a verified numerical tolerance — built
for researchers migrating off Stata/R and for Python users who need causal
inference, it is the econometrics toolkit a Stata/R researcher would reach for,
but native in Python.**

verimetrics was called **open-econs** until 2.0. Coming from
`import open_econs as oe`? See [migrating to 2.0](https://github.com/qmanhbeo/verimetrics/blob/main/docs/migrating_to_2.0.md).

**Start here:** [your first regression in five minutes, for Stata users](https://github.com/qmanhbeo/verimetrics/blob/main/docs/tutorials/quickstart_stata.md)
· [every check against Stata and R, with its tolerance](https://github.com/qmanhbeo/verimetrics/blob/main/docs/parity.md)

The estimators are compared with Stata and R reference output on every push:
the [parity page](https://github.com/qmanhbeo/verimetrics/blob/main/docs/parity.md) lists each comparison, the command it is
checked against, the tolerance, and what is not checked yet. The methodology
notes explain the known differences in conventions.

It covers 40+ estimators in one consistent API: OLS, fixed effects, IV/2SLS,
GMM & Arellano-Bond, logit/probit/mlogit, Oaxaca-Blinder, nonlinear least
squares, the full difference-in-differences family (Callaway-Sant'Anna,
Sun-Abraham, Gardner DID2S, event studies), regression discontinuity,
propensity-score & coarsened-exact matching, synthetic control with permutation
inference, and a time-series module (ARIMA, VAR/VECM, GARCH, ARDL/UECM with the
Pesaran-Shin-Smith bounds test, unit-root & cointegration).

## Install

```bash
pip install verimetrics                      # core estimators
pip install verimetrics[plot]                # + matplotlib for .plot()
pip install verimetrics[nls]                 # + sympy for nls()
pip install verimetrics[dev,lint]            # + development & linting tools
```
Requires Python ≥ 3.10.

## Quick start

Fit an ordinary least squares model of income using education and age, with
heteroskedasticity-robust standard errors. This example uses a small synthetic
dataset.

```python
import verimetrics as vm
import pandas as pd

df = pd.DataFrame({
    "income": [30, 45, 55, 70, 85, 40, 60, 95],
    "education": [10, 12, 14, 16, 18, 11, 15, 20],
    "age": [42, 30, 52, 26, 45, 21, 35, 29],
})

r = vm.ols("income ~ education + age", data=df, vcov="HC1")
print(r.tidy().to_string(index=False))
r.export("coefficients.csv")
```

In the `education` row, `estimate` is the estimated change in income per
additional year of education, holding age fixed. `std_error` is the HC1 standard
error, and `conf_low` and `conf_high` are the endpoints of the 95% confidence
interval. Every result's `tidy()` uses these same seven columns, so tables from
different models stack; `summary()` keeps Stata's labels. The same
table is saved to `coefficients.csv` in your current directory.

To compare models side by side, as in a paper, pass them to `vm.etable`:

```python
m2 = vm.ols("income ~ education", data=df, vcov="HC1")
print(vm.etable([m2, r], drop=["Intercept"]))
print(vm.etable([m2, r]).to_latex())   # booktabs table for LaTeX
```

For more worked examples, see the [Applied Micro Tour](https://github.com/qmanhbeo/verimetrics/blob/main/docs/tutorials/applied_micro_tour.md)
([open in Colab](https://colab.research.google.com/github/qmanhbeo/verimetrics/blob/main/docs/tutorials/applied_micro_tour.ipynb)),
[difference-in-differences](https://github.com/qmanhbeo/verimetrics/blob/main/docs/tutorials/did.md),
[matching](https://github.com/qmanhbeo/verimetrics/blob/main/docs/tutorials/psm.md), and
[synthetic control](https://github.com/qmanhbeo/verimetrics/blob/main/docs/tutorials/synth_control.md).

## Replicated papers

Published tables, reproduced with verimetrics from one Python file each. Every
number is compared with the printed one, and the results are in the repository.

| Paper | Method | Numbers that match |
|---|---|---|
| [Acemoglu, Naidu, Restrepo & Robinson (2019), *Democracy Does Cause Growth*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/anrr2019_democracy_growth/README.md) | Fixed effects, Arellano-Bond GMM | 130 of 130 |
| [Autor, Dorn & Hanson (2013), *The China Syndrome*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/adh2013_china_syndrome/README.md) | Weighted 2SLS | 60 of 60 |
| [Roodman (2009), *How to Do xtabond2*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/roodman2009_xtabond2/README.md) | Difference and system GMM | 146 of 147 |
| [Angrist & Krueger (1991), *Does Compulsory School Attendance Affect Schooling and Earnings?*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/ak1991_quarter_of_birth/README.md) | 2SLS with up to 180 instruments | 313 of 336 |
| [Angrist & Lavy (1999), *Using Maimonides' Rule*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/al1999_maimonides_rule/README.md) | 2SLS | 524 of 564 |
| [Acemoglu, Johnson & Robinson (2001), *Colonial Origins*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/ajr2001_colonial_origins/README.md) | 2SLS | 110 of 112 (8 after the paper's coarser rounding) |
| [Card & Krueger (1994), *Minimum Wages and Employment*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/ck1994_minimum_wages/README.md) | Difference-in-differences | 77 of 85 |
| [Dehejia & Wahba (1999), *Training Programs*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/dw1999_training_programs/README.md) | OLS (partial) | 11 of 12 |
| [Lee (2008), *Randomized Experiments from Non-random Selection in U.S. House Elections*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/lee2008_house_elections/README.md) | Regression discontinuity | 55 of 55 |
| [Callaway & Sant'Anna (2021), *Difference-in-Differences with Multiple Time Periods*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/cs2021_minimum_wage/README.md) | Staggered difference-in-differences | 16 of 16 |
| [Sun & Abraham (2021), *Estimating Dynamic Treatment Effects in Event Studies*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/sa2021_fixest_staggered/README.md) | Staggered event study | 40 of 40 |
| [Zeileis, Kleiber & Jackman (2008), *Regression Models for Count Data in R*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/zkj2008_doctor_visits/README.md) | Poisson, negative binomial | 59 of 60 |
| [Henningsen, *Estimating Censored Regression Models in R*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/henningsen_censreg_affairs/README.md) | Tobit | 32 of 32 |
| [Christensen (2019), *Cumulative Link Models for Ordinal Regression*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/christensen2019_wine/README.md) | Ordered logit | 24 of 24 |
| [Koenker, *Quantile Regression in R: A Vignette*](https://github.com/qmanhbeo/verimetrics/blob/main/replication/koenker_engel/README.md) | Quantile regression | 12 of 12 |

[All replications](https://github.com/qmanhbeo/verimetrics/blob/main/replication/README.md), with what does not match and why.

## Stata / R → verimetrics (top mappings)

| Stata / R | verimetrics |
|-----------|------------|
| `regress` (Stata) | `vm.ols()` |
| `xtreg, fe` (Stata) | `vm.fe()` |
| `ivregress 2sls` / `AER::ivreg` | `vm.iv()` |
| `xtabond2` (Stata) | `vm.abond()` |
| `csdid` (Stata) / `did` (R) | `vm.did_cs()` |
| `eventstudyinteract` (Stata) / `fixest::sunab` (R) | `vm.did_sa()` |
| `did2s` (Stata) / `fixest::did2s` (R) | `vm.did_gardner()` |
| `rdrobust` (Stata) | `vm.rdd()` |
| `teffects psmatch` (Stata) / `MatchIt` (R) | `vm.psm()` |
| `synth_runner` (Stata) / `synth` (R) | `vm.synth()` / `vm.placebo_space()` / `vm.placebo_time()` |

Full mapping: [docs/stata-r-mapping.md](https://github.com/qmanhbeo/verimetrics/blob/main/docs/stata-r-mapping.md). Migration
guides: [Stata](https://github.com/qmanhbeo/verimetrics/blob/main/docs/migrating_from_stata.md) / [R](https://github.com/qmanhbeo/verimetrics/blob/main/docs/migrating_from_r.md).
Upgrading from 1.x: [what changed in 2.0](https://github.com/qmanhbeo/verimetrics/blob/main/docs/migrating_to_2.0.md).

## Stata and R reference coverage

These are examples of reference comparisons. See the methodology notes and
fixture tests for the supported specifications, tolerances, and known differences.

| Family | Stata anchor | R anchor | Robust / cluster SE |
|--------|--------------|----------|---------------------|
| OLS / WLS | `reg`, `newey` | `lm` | ✓ robust, cluster, HC0–HC3, HAC |
| Fixed effects (2-way) | `xtreg y x i.year, fe` | `plm` | See the tutorial for the specification and covariance options |
| IV / 2SLS | `ivregress 2sls` | `AER::ivreg` | ✓ robust, cluster, HC0–HC3 (HAC = R-reference) |
| Arellano-Bond (difference and system GMM) | `xtabond2` | — | Difference GMM includes Windmeijer SE checks; both checked on an unbalanced panel against published output |
| Poisson (PPML) | `ppmlhdfe` | `fixest::fepois` | ✓ cluster **and** non-clustered robust (CGZ) |
| Tobit (censored) | `tobit` | `AER::tobit` | ✓ OIM, robust, cluster |
| Ordered logit / probit | `ologit` / `oprobit` | `MASS::polr` | ✓ OIM **and** robust (HC1) |
| Negative binomial | `nbreg` | `glm.nb` / `fenegbin` | ✓ cluster; Stata `constant` dispersion toggle |
| Logit / probit / mlogit | `logit` / `probit` / `mlogit` | `glm` / `nnet` | ✓ |
| DiD (CS2021, Gardner, Sun-Abr, ES) | `csdid` / `did2s` / `eventstudyinteract` | `did` / `fixest` | ✓ |
| RDD | `rdrobust` | `rdrobust` | ✓ |
| PSM / CEM | `teffects psmatch` / `cem` | `MatchIt` / `cem` | ✓ |
| Synthetic control | `synth_runner` | `synth` | ✓ + permutation inference |
| ARDL/UECM, VAR, GARCH, ARIMA, unit-root | `ardl` / `var` / `arch` | `ARDL` / `vars` / `rugarch` | ✓ (TS CV vintage labelled) |
| Robust regression (M/MM) | `rreg` | `MASS::rlm` | ✓ bisquare M-estimator |

## Performance

v1.0.3 hardens hot loops with **bit-identical** vectorization/parallelization —
no parity tolerance loosened: `psm` is ~4× faster (k-NN + variance loops
batched), `_hac_S` Newey-West accumulation is a single `einsum`, and `did_cs`
bootstrap runs through an opt-in `parallel=` pool. GPU offload was evaluated
and deliberately declined (BLAS is already CPU-threaded). Full detail:
[docs/performance.md](https://github.com/qmanhbeo/verimetrics/blob/main/docs/performance.md).

## Compare

Compare features with statsmodels, linearmodels, and fixest:
[docs/comparison.md](https://github.com/qmanhbeo/verimetrics/blob/main/docs/comparison.md).

## Documentation

- [Methodology](https://github.com/qmanhbeo/verimetrics/tree/main/methodology/) — per-estimator math, assumptions, inference, and
  Stata/R equivalents.
- [Tutorials](https://github.com/qmanhbeo/verimetrics/blob/main/docs/tutorials/README.md) — OLS, FE, IV, DiD, RDD, PSM, synthetic
  control walkthroughs.
- [Roadmap](https://github.com/qmanhbeo/verimetrics/blob/main/ROADMAP.md) · [Changelog](https://github.com/qmanhbeo/verimetrics/blob/main/CHANGELOG.md) ·
  [v1.1.0 release notes](https://github.com/qmanhbeo/verimetrics/blob/main/docs/release_notes_v1.1.0.md) ·
  [v1.0.3 release notes](https://github.com/qmanhbeo/verimetrics/blob/main/docs/release_notes_v1.0.3.md)

## Development

```bash
pip install -e ".[dev]"
python -m pytest -m "not synth_placebo"
```

## License

MIT
