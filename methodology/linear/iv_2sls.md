---
method: iv_2sls
aliases:
  - instrumental variables
  - two-stage least squares
  - 2SLS
  - IV
category: linear
api:
  - vm.iv()
context_api: []
panel_api: []
panel_context_api: []
problem:
  - endogenous regressors
  - causal identification
estimator: two-stage least squares (IV-2SLS)
stata_equivalent:
  - ivregress 2sls
r_equivalent:
  - AER::ivreg
  - linearmodels IV2SLS
status: mature
tier: 1
references:
  - hausman1978
  - hansen1982
  - stockyogo2005
---

# IV/2SLS Instrumental Variables Regression in Python — Stata `ivregress 2sls` / R `AER::ivreg` Parity

> **Estimator summary**: verimetrics implements two-stage least squares (IV-2SLS) via linearmodels, supporting a three-part formula syntax (`y ~ exog | endog ~ instruments`), robust and unadjusted variance estimation, first-stage F diagnostics, Cragg-Donald weak-instrument statistics, and Hansen J overidentification tests.

## Overview

IV-2SLS estimates causal effects when one or more regressors are correlated with the error term (endogenous). verimetrics wraps the `linearmodels.iv.IV2SLS` estimator, using the formulaic library for model-matrix construction and formula parsing.

Two code paths exist inside `iv()`:

- **New syntax** (`y ~ exog | endog ~ instruments`): explicitly separates exogenous controls from endogenous regressors. This is the recommended form.
- **Legacy syntax** (`y ~ rhs | instruments`): treats all right-hand-side variables as endogenous and all instrument-list variables as instruments. Emits a `FutureWarning` and is not recommended for applied work.

### Default Covariance

The default `cov_type="robust"` produces heteroskedasticity-consistent standard errors (HC0 equivalent without finite-sample correction). This differs from the verimetrics library-wide HC2 default used by `vm.ols()` and `vm.fe()`.

## Mathematical Formulation

### Structural Model

\[
y_i = X_i \beta + W_i \gamma + \varepsilon_i, \quad i = 1, \dots, n
\]

where `y_i` is the scalar outcome, `X_i` is a `1 × k` row vector of **endogenous** regressors (correlated with `ε_i`), and `W_i` is a `1 × p` row vector of **exogenous** regressors (uncorrelated with `ε_i`, typically including a constant). OLS on this equation is inconsistent because `Cov(X, ε) ≠ 0`.

### First-Stage Equation

\[
X_i = Z_i \pi + W_i \delta + \nu_i
\]

where `Z_i` is a `1 × L` row vector of **instruments** (excluded from the structural equation). The first stage projects each endogenous regressor onto the instruments and exogenous controls. Instrument relevance requires `rank(π) = k` (the instruments are correlated with the endogenous regressors after partialling out `W_i`).

### Two-Stage Least Squares

1. Regress each endogenous variable `X_j` on `Z` and `W`. Obtain fitted values `\hat{X}_j = Z \hat{\pi}_j + W \hat{\delta}_j`.
2. Stack the fitted values: `\hat{X} = [\hat{X}_1, \dots, \hat{X}_k]`.
3. Regress `y` on `\hat{X}` and `W`:

\[
\hat{\beta}_{2SLS} = (\tilde{X}'\tilde{X})^{-1} \tilde{X}'y, \quad \tilde{X} = [\hat{X}, W]
\]

The 2SLS estimator is numerically equivalent to:

\[
\hat{\beta}_{2SLS} = (X' Z (Z' Z)^{-1} Z' X)^{-1} X' Z (Z' Z)^{-1} Z' y
\]

This is the standard IV estimator when `L ≥ k` (order condition for identification).

### Key Quantities of Interest

- Coefficients `β̂` and `γ̂` — structural parameters
- Standard errors `SE(β̂_j)` — type depends on `cov_type`
- z-statistics `z_j = β̂_j / SE(β̂_j)` (normal approximation)
- p-values (normal-based)
- 95% confidence intervals (normal-based)
- First-stage F-statistic per endogenous regressor
- Cragg-Donald Wald F-statistic (minimum eigenvalue of the matrix first-stage F)
- Sargan statistic (overidentification test for `L > k`), `.hansen_j_stat` for historical reasons

## Assumptions

1. **Linear structural equation**: The conditional mean is linear in parameters.
2. **Exclusion restriction**: `Cov(Z_i, ε_i) = 0` — instruments affect the outcome only through the endogenous regressors.
3. **Instrument relevance**: `rank(π) = k` — instruments are correlated with the endogenous regressors after controlling for `W_i`. Weak relevance (small first-stage F) leads to bias and non-normal inference.
4. **No perfect collinearity**: The projection `\tilde{X} = [\hat{X}, W]` has full column rank.
5. **Conditional homoskedasticity** (for `cov_type="nonrobust"` inference): `Var[ε_i | Z_i, W_i] = σ²`.
6. **Stable unit treatment value (SUTVA)**: No interference between units.

Assumptions 1–4 are required for consistency of 2SLS. Assumption 5 is only required for the classical ("unadjusted") variance estimator. Assumption 2 is untestable; assumption 3 can be assessed via the first-stage F-statistic.

## Estimator Derivation

2SLS solves the sample analogue of the population moment condition `E[Z_i ε_i] = 0`:

\[
\frac{1}{n} \sum_i Z_i (y_i - X_i \beta - W_i \gamma) = 0
\]

Substituting `ε_i = y_i - X_i β - W_i γ` and solving for the parameters gives the closed-form expression above. When `L = k` (just-identified), 2SLS is identical to the indirect least-squares estimator. When `L > k` (overidentified), 2SLS chooses the linear combination of instruments that minimises the asymptotic variance.

### Computation and collinear columns

One QR of `[W, Z, X, y]`, taken over blocks of rows (`triangular_factor`), gives the
first-stage coefficients, the fitted `X̂`, the iid first-stage covariance and the
length of the projection of the residuals on the instruments (Sargan). Every 2SLS
covariance depends on `Z` only through `X̂`, so linearmodels is given `X̂` as the
instruments: the model is then exactly identified with the same estimates and standard
errors, and no n-row pseudo-inverse is needed. Never form `P_Z` (n by n).

Columns are left out in formula order (`find_collinear`, tolerance 1e-7): regressors
first, exogenous before endogenous, then instruments given the exogenous regressors.
Dropping a redundant instrument leaves the span, hence every estimate, as it was. The
Sargan degrees of freedom count the kept instruments. Checked on Angrist and Krueger
(1991): 29, 27, 179 and 177, as printed.

`I(age ** 2)` beside year dummies is nearly collinear. On their Table V, column (4),
we give 0.07599957 whether or not age is centred first; a posted Stata log gives
0.0759988. That gap of 8e-7 is rounding in the log's computation, not a convention.

## Inference

### Covariance Estimators

The `cov_type` parameter is mapped to linearmodels conventions.  The
**`debiased`** toggle (default `False`) controls the variance scale
`s2 = SSR/dof` and the cluster SSC, selecting the Stata-vs-R convention:

| verimetrics `cov_type` | linearmodels `cov_type` | `debiased=False` (Stata) | `debiased=True` (R) |
|------------------------|------------------------|--------------------------|---------------------|
| `"nonrobust"` | `"unadjusted"` | `s2 = SSR/N` | `s2 = SSR/(N−K)` |
| `"robust"` / `"HC0"` | `"robust"` | `s2 = SSR/N` (HC0 meat) | `s2 = SSR/(N−K)` |
| `"HC1"` | `"robust"` | `s2 = SSR/N` (HC1 meat) | `s2 = SSR/(N−K)` (HC1 meat) |
| `"HC2"` / `"HC3"` | `"robust"` | maps to same linearmodels robust | maps to same linearmodels robust |
| `cluster="c"` | `"clustered"` | **no** SSC (Stata `ivregress` default) | `G/(G−1)` SSC (R `sandwich::vcovCL`) |

**Stata-vs-R SE divergence (source-confirmed 2026-07-17):** Stata's
`ivregress 2sls` uses `s2 = SSR/N` for BOTH nonrobust and `vce(robust)` (no
`N−K` correction unless `small`), and applies **no** SSC to cluster SEs.
R's `AER::ivreg` + `sandwich` uses `s2 = SSR/(N−K)` for nonrobust/HC and the
`G/(G−1)` SSC for cluster.  These are both legitimately labeled "HC1"/"robust"
but produce SEs that differ by `√(N/(N−K))` (homoskedastic) or `√(G/(G−1))`
(cluster).  OE exposes `debiased` to choose (rule 15); **default `False`
matches Stata** (preserving existing Stata parity).  The R-parity test suite
(`tests/r/tests/test_r_iv.py`) passes `debiased=True` and asserts ≤1e-6 against
R (the residual ~2.5e-7 gap is independent AER/sandwich vs linearmodels
implementation noise, well within 1e-6 — rule 2).

**Key distinction**: HC0, HC2, and HC3 all map to the same linearmodels robust
covariance because linearmodels does not implement leverage-adjusted HC2/HC3 for
IV. This differs from the OLS implementation, where HC0–HC3 are distinct.

The robust IV covariance is:

\[
V_{\text{robust}} = (\tilde{X}'\tilde{X})^{-1} \tilde{X}' \operatorname{diag}(\hat{e}_i^2) \tilde{X} (\tilde{X}'\tilde{X})^{-1}
\]

where `\hat{e}_i = y_i - [X_i, W_i]' \hat{\theta}` are the 2SLS structural residuals and `\tilde{X} = [\hat{X}, W]` are the second-stage regressors.

The unadjusted (homoskedastic) covariance is:

\[
V_{\text{nonrobust}} = \hat{\sigma}^2 (\tilde{X}'\tilde{X})^{-1}, \quad \hat{\sigma}^2 = \frac{1}{\text{dof}} \sum_i \hat{e}_i^2
\]

with `dof = N` when `debiased=False`, `dof = N−K` when `debiased=True`.

### Default Behavior

| Parameter | Default |
|-----------|---------|
| `cov_type` | `"robust"` |
| Inference | z-based (normal approximation) |
| CIs | `β̂ ± 1.96 × SE` (normal) |

The default `"robust"` corresponds to HC0 without finite-sample correction. Use `cov_type="HC1"` to match Stata's `ivregress 2sls, robust` (which applies `n/(n−k)` correction). Use `cov_type="nonrobust"` for classical homoskedastic inference.

### Technical Deviations from External Software

| Feature | verimetrics | Stata | R (`AER::ivreg`) |
|---------|------------|-------|-------------------|
| Default robust SE (nonrobust/robust) | `debiased=False`: `s2=SSR/N` (Stata) | `s2=SSR/N` (`ivregress 2sls`) | `s2=SSR/(N−K)` (AER/sandwich) |
| HC0/HC2/HC3 distinction | All map to same linearmodels robust | Distinct formulas | Distinct formulas via `vcovHC` |
| Inference distribution | z-based (normal) | t-based (`df = n−k−p`) | t-based |
| Stata `ivregress 2sls, robust` match | `cov_type="HC1", debiased=False` (default) | Default robust | — |
| R `vcovHC(type="HC1")` match | `cov_type="HC1", debiased=True` | — | Default robust |
| First-stage F | Excluded instruments, per endogenous variable, using `vcov` | `estat firststage`, `ivreg2, first` (verified) | AER "Weak instruments" (verified) |
| Weak instrument critical values | Not implemented (user compares against Stock-Yogo) | `estat weakiv` | Available |
| Hansen J overidentification | Yes (via linearmodels sargan) | `estat overid` | `summary()` output |
| Cluster-robust SE | `cluster="<col>"` (one-way); `debiased=False` no SSC (Stata), `debiased=True` `G/(G−1)` SSC (R) | `ivregress 2sls, vce(cluster)` | `vcovCL` |
| HAC SE | `cov_type="HAC", lags=, time=` | `ivregress 2sls, vce(hac)` **NOT supported (rc=111)** — R-ref only | Not directly |
| Predict | Not implemented | Yes | `predict()` |
| FE IV (`entity=`) | pyfixest `feols` within-path | `xtivreg y w (x=z), fe` | `plm`/`lfe` (no AER FE) |

### Fixed-effects IV: Stata `xtivreg, fe` parity (source-verified 2026-07-17, RESOLVED 2026-07-17)

`iv(..., entity="id")` routes through pyfixest `feols` (within-demeaned IV).
Coefficients match Stata `xtivreg, fe` **exactly** (within-transform sweeps
the intercept; both return only the exogenous/endogenous slopes).

Standard errors match Stata `xtivreg, fe` to ≤1e-6 for **both** `nonrobust`
and `robust` (N=500, n_g=50, K=3):

| `cov_type` | Stata SE(w) | OE SE(w) | Stata SE(x) | OE SE(x) | match |
|------------|-------------|----------|-------------|----------|-------|
| `nonrobust` | 0.0555038 | 0.0555038 | 0.067038 | 0.067038 | ✅ exact |
| `robust`/`HC1` (default `fe_robust="xtivreg"`) | 0.0523534 | 0.0523534 | 0.073104 | 0.073104 | ✅ exact |

**Root cause — Stata `vce(robust)` is cluster-robust by the entity id, NOT a
heteroskedastic HC estimator.** Verified directly against `xtivreg.ado`
(`within` program): the `cluster` local is set to `2` for `vce(robust)`, which
runs `_regress ..., cluster(`id')` on the demeaned data. The within-transform
line-1816 rescale `(e(df_r)/(e(df_r)-n_g+1))` applies **only** to
`cluster==0` (nonrobust `conventional`), never to robust. The inner
`_regress, cluster(id)` returns SE(w)=0.0523534 (df_r=49), identical to the
outer `xtivreg, fe vce(robust)` (df_rz=448) — so the path is confirmed. A
candidate `fe_dof` df-rescale toggle was tested and made SEs **worse**
(0.0602 vs Stata 0.0524), confirming the divergence is in the estimator
*type*, not the df.

**OE resolution — `fe_robust` toggle (rule 15).** When FE is present and
`cov_type` is one of `robust`/`HC1`/`heteroskedastic` with no explicit
`cluster`, OE selects the robust VCE per `fe_robust`:

| `fe_robust` | pyfixest `vcov` | matches Stata `xtivreg, fe vce(robust)`? |
|-------------|-----------------|------------------------------------------|
| `"xtivreg"` (default) | `{"CRV1": <entity col>, "debiased": debiased}` | ✅ exact (≤1e-6) |
| `"hetero"` | `"HC1"` (pre-fix behavior) | ❌ ~8.5% high — preserved as an explicit alternative |

`fe_robust` is a convention toggle, not a bug fix: `"xtivreg"` is the Stata
parity path; `"hetero"` preserves the legacy pyfixest-HC1-on-demeaned-data
behavior for users who want it (it does NOT match Stata — documented). An
explicit `cluster=` argument takes precedence over `fe_robust` (cluster is
user intent). `debiased` still applies its SSC (`G/(G-1)`) on top of CRV1; at
G=50 the effect is below 1e-6, so Stata (`debiased=False`) and R-style
(`debiased=True`) both reproduce Stata's 0.052353 for this dataset.

**Parity test:** `tests/stata/tests/test_stata_iv.py::TestIVFEStata` asserts
both `nonrobust` and `robust` coef+SE against `iv_fe.dta` (regenerated
2026-07-17) to ≤1e-6, plus a fixture-derived robust SE guard.



## Implementation Details

### Formula Interface

IV uses a three-part formula parsed by the custom `_parse_iv_formula` function (shared with `gmm()`):

```
y ~ exogenous_vars | endogenous_vars ~ instruments
```

For example:

```
y ~ w1 + w2 | x1 ~ z1 + z2
```

where:
- `y` — dependent variable (left of `~`)
- `w1 + w2` — exogenous regressors (between `~` and `|`)
- `x1` — endogenous regressor (between `|` and `~`)
- `z1 + z2` — instruments (right of the inner `~`)

When no inner `~` is present (legacy syntax):

```
y ~ x1 + w1 | z1 + z2
```

the implementation treats **all** right-hand-side variables (`x1 + w1`) as endogenous and `z1 + z2` as instruments. A `FutureWarning` is emitted.

The formula is parsed by the formulaic library. Missing columns raise a descriptive error.

### Backend

The estimation is delegated entirely to `linearmodels.iv.IV2SLS`:

1. `_parse_iv_formula` splits the formula, builds model matrices, aligns rows across y/X/instruments, and separates exogenous/endogenous indices.
2. `linearmodels.iv.IV2SLS(y, X_exog, X_endog, Z).fit(cov_type, debiased)` performs the 2SLS estimation.
   `X_exog` and `X_endog` are passed as DataFrames named after the formula's model-matrix columns. linearmodels labels bare arrays `exog.0`, `exog.1`, `endog`, and before 1.4.5 those labels leaked into `coefficients`, `tidy()` and `first_stage_f`. Column order is unchanged, so the numbers are identical and `_iv_hc_sandwich` still aligns positionally.
3. Covariance mapping converts verimetrics `cov_type` values to linearmodels conventions.
4. Results are extracted and wrapped in an `IVResult` object.

### Result Object

Returns an `IVResult` (immutable via `BaseModel._freeze()`):

| Attribute | Type | Description |
|-----------|------|-------------|
| `.coefficients` | `pd.Series` | Coefficient estimates, named by variable (intercept + exog + endog) |
| `.std_errors` | `pd.Series` | Standard errors |
| `.z_stats` | `pd.Series` | z-statistics (normal-based) |
| `.p_values` | `pd.Series` | p-values (normal-based) |
| `.conf_int` | `pd.DataFrame` | 95% confidence intervals (normal critical values) |
| `.rsd` | `float` | Residual standard deviation `√(σ̂²)` |
| `.nobs` | `int` | Observations used |
| `.df_resid` | `int` | Residual degrees of freedom |
| `.df_model` | `int` | Model degrees of freedom |
| `.cov_type` | `str` | Label for the covariance estimator used |
| `.first_stage_f` | `pd.Series` | First-stage F of the excluded instruments, per endogenous variable |
| `.cragg_donald_stat` | `float` | Cragg-Donald Wald F-statistic (minimum eigenvalue, iid errors) |
| `.hansen_j_stat` | `float` | Hansen J overidentification chi-squared statistic |
| `.hansen_j_p_value` | `float` | Hansen J p-value |
| `.fitted_values` | `pd.Series` | Fitted values `\hat{y} = X\hat{β} + W\hat{γ}` |
| `.residuals` | `pd.Series` | 2SLS structural residuals |
| `.call` | `dict` | Captured call arguments |

| Method | Description |
|--------|-------------|
| `.tidy()` | Coefficient table (DataFrame) with Variable, Coef, Std Err, z, P>|z|, 0.025, 0.975 |
| `.summary()` | Pretty-printed results including first-stage F, Cragg-Donald, Hansen J |
| `.vcov()` | Variance-covariance matrix (from linearmodels `_fit.cov`) |
| `.first_stage()` | DataFrame of first-stage F-statistics |
| `.export(path)` | Save as `.json` or `.csv` |
| `.to_latex()` / `.to_html()` | Export formatted tables |

`.predict()` is **not** implemented for IV results.

### Weak Instrument Diagnostics

`first_stage_f` tests the **excluded instruments only**. Each endogenous variable is regressed on the exogenous regressors and the instruments by OLS, and

\[
F = \hat{\pi}' \, \hat{V}_{\pi}^{-1} \, \hat{\pi} / L
\]

where `π̂` holds the `L` instrument coefficients and `V̂_π` is their block of the OLS covariance. The covariance follows `vcov`: classical for `"iid"`, `HC0`-`HC3`, cluster-robust with `G/(G−1)·(N−1)/(N−K)`, or Newey-West. `convention` has no effect, because Stata `regress` and R `lm` + `sandwich` agree on OLS corrections.

`cragg_donald_stat` is the minimum eigenvalue of the matrix version of this F (Stock & Yogo 2005):

\[
\lambda_{min}\left( \hat{\Sigma}_{VV}^{-1} \, \tilde{X}' P_{\tilde{Z}} \tilde{X} / L \right), \qquad \hat{\Sigma}_{VV} = \hat{V}'\hat{V} / (N-K)
\]

with `X̃` and `Z̃` net of the exogenous regressors. It assumes iid errors whatever `vcov` is, so it does not change with `vcov`. With one endogenous variable it equals the iid first-stage F.

**Root cause of the error up to 2.0.1.** Without fixed effects, `first_stage_f` was linearmodels' `first_stage.individual[var].f_statistic`. That statistic tests every slope in the first stage, controls included, and with `debiased=False` it is a chi2 not divided by its degrees of freedom. A strong control could therefore make weak instruments look strong: in column 8 of Table 4 of Acemoglu, Johnson & Robinson (2001) it gave 31.2 where the F is 3.46. `cragg_donald_stat` was the minimum of the per-variable F's, which is not the Cragg-Donald statistic with several endogenous variables, and it moved with `vcov`. The fixed-effects path took F from pyfixest and was already right; only its Cragg-Donald changed.

Both are checked against R to 1e-6 (`tests/r/tests/test_r_iv_first_stage.py`): F against `AER`'s "Weak instruments" diagnostic, Cragg-Donald against canonical correlations. 

Stata, checked 2027-01-01:

- The `estat firststage` output printed in [R] ivregress postestimation, examples 3 and 4 (13.2978 and 2.51666), is reproduced digit for digit (`tests/stata/tests/test_stata_iv.py`).
- 13 first-stage cases of stored Stata `ivreg2` output, published with the R package `ivreg2r` 0.1.0, match within 1e-8 relative: iid, robust and cluster, with one and three endogenous variables, and without a constant. That package is GPL-3, so its files are not copied here. This confirms that the robust F uses the `N/(N−K)` factor and the cluster F uses `G/(G−1)·(N−1)/(N−K)`.

This is a standard weak-instrument diagnostic. The conventional Stock & Yogo (2005) critical values for the Cragg-Donald statistic depend on:
- the number of endogenous regressors (`k`)
- the number of instruments (`L`)
- the desired maximal bias or maximal size distortion

verimetrics reports the Cragg-Donald statistic but does **not** embed critical values or produce a weak-instrument decision rule. Users should compare `result.cragg_donald_stat` against the Stock-Yogo tables.

### Overidentification Test

When `L > k` (more instruments than endogenous regressors), the Hansen J statistic is computed by linearmodels' `sargan` property:

```python
overid = fitted.sargan
hansen_j = float(overid.stat)
hansen_p = float(overid.pval)
```

With fixed effects, the statistic is `N·R²` from regressing the 2SLS residuals on the exogenous regressors and the instruments with the same fixed effects absorbed (`_fe_overid_test`). Instruments absorbed by the fixed effects do not count as restrictions. Up to 2.0.1 the raw matrices were used, so the value was that of the model without fixed effects. Checked against `fixest` (`fitstat(~sargan)`) with one-way and two-way effects.

Both paths report the **Sargan** statistic, which assumes iid errors whatever `vcov` is, although the attribute is named `hansen_j_stat`. Hansen's robust J is not available in `iv()`; see `FUTURE_WORK.md`.

The null hypothesis is that all instruments are valid (exogenous and correctly excluded from the structural equation). A small p-value indicates that one or more instruments may be invalid.

For just-identified models (`L = k`), the Hansen J statistic is NaN (the test is not defined).

### Covariance Label Convention

| `cov_type` value | `.cov_type` label |
|------------------|-------------------|
| `"nonrobust"` | `"nonrobust"` |
| `"robust"` | `"robust"` |
| `"HC0"` | `"HC0"` |
| `"HC1"` | `"HC1"` |
| `"HC2"` | `"HC2"` |
| `"HC3"` | `"HC3"` |

The label matches the user-facing `cov_type` (not the mapped linearmodels value).

### Covariance Mapping Details

The `_IV_COV_MAP` translates `cov_type` to linearmodels; the `debiased`
parameter is passed straight through to `IV2SLS.fit(debiased=...)`:

```python
_IV_COV_MAP = {
    "nonrobust": "unadjusted",
    "HC0": "robust",
    "HC1": "robust",
    "HC2": "robust",
    "HC3": "robust",
    "robust": "robust",
    "heteroskedastic": "robust",
    "unadjusted": "unadjusted",
    "homoskedastic": "unadjusted",
}
# debiased is passed through directly (default False = Stata convention).
```

### Missing Data

Rows with any NaN in the formula variables are dropped with a `RuntimeWarning`. Missing values are handled by formulaic's `na_action="drop"` during model-matrix construction and by explicit index alignment between y/X and instrument matrices.

### Numerical Checks

- **Singular second-stage**: linearmodels raises an error if `\tilde{X} = [\hat{X}, W]` is rank-deficient.
- **Underidentification**: If `L < k`, linearmodels raises an error (order condition violated).
- **Weak identification**: No automatic warning is issued; users should inspect `cragg_donald_stat`.

## Stata / R Equivalents

### Stata

| verimetrics | Stata | Notes |
|------------|-------|-------|
| `vm.iv("y ~ w | x ~ z", data=df)` | `ivregress 2sls y w (x = z)` | New syntax with exogenous controls |
| `vm.iv("y ~ w | x ~ z", data=df, cov_type="HC1")` | `ivregress 2sls y w (x = z), robust` | HC1 robust SEs matching Stata |
| `vm.iv("y ~ w | x ~ z", data=df, cov_type="nonrobust")` | `ivregress 2sls y w (x = z)` | Homoskedastic SEs (Stata default) |
| `r.first_stage_f`, `r.cragg_donald_stat` | `estat firststage` | First-stage diagnostics |

**Parameter mapping**: Stata's `ivregress 2sls` syntax places endogenous regressors in parentheses with instruments. verimetrics uses a three-part formula with explicit `| endog ~ instruments` syntax. Stata defaults to homoskedastic SEs; verimetrics defaults to robust (HC0). Use `cov_type="HC1"` to match Stata's `robust` option.

### R

| verimetrics | R | Notes |
|------------|---|-------|
| `vm.iv("y ~ w | x ~ z", data=df, debiased=True)` | `AER::ivreg(y ~ w + x | w + z, data=df)` then `sqrt(diag(vcov(fit)))` | nonrobust SEs match (`s2=SSR/(N−K)`) |
| `vm.iv("y ~ w | x ~ z", data=df, cov_type="HC1", debiased=True)` | `coeftest(vcov=vcovHC, type="HC1")` | Matches HC1 |
| `vm.iv("y ~ w | x ~ z", data=df, cluster="c", debiased=True)` | `vcovCL(fit, cluster=~c, type="HC1")` | Matches cluster (`G/(G−1)` SSC) |
| `r.first_stage_f` | `summary(..., diagnostics=TRUE)` | R reports partial F |

**Note:** `AER::ivreg`'s 3-part syntax is `y ~ regressors | instruments`
(all RHS variables before `|` are treated as endogenous regressors).  To
replicate OE's `y ~ w | x ~ z` (w exogenous, x endogenous), pass
`y ~ w + x | w + z` (repeating the exogenous `w` on both sides instruments it
with itself).  `ivreg2` (the canonical R IV tool with `vce()` options) is
**NOT available for R 4.6.1** on this machine (removed from CRAN); parity is
established against `AER::ivreg` + `sandwich` instead (2026-07-17).

## API Examples

### Basic IV with Exogenous Controls (Recommended Syntax)

```python
import verimetrics as vm

result = vm.iv("y ~ w | x ~ z1 + z2", data=df)
print(result.tidy())
#   Variable      Coef    Std Err        z    P>|z|      0.025      0.975
# 0   Intercept  1.023073  0.062101  16.4730  0.00000  0.901357  1.144789
# 1           w  2.105115  0.058751  35.8310  0.00000  1.989964  2.220265
# 2           x  0.486751  0.041963  11.5995  0.00000  0.404505  0.568998
```

### Legacy Syntax (All RHS Endogenous)

```python
result = vm.iv("y ~ x | z1 + z2", data=df)
```

This emits a `FutureWarning`.

### Homoskedastic Standard Errors (matching Stata default)

```python
result = vm.iv("y ~ w | x ~ z", data=df, cov_type="nonrobust")
```

### Robust Standard Errors (HC1 matching Stata `ivregress 2sls, robust`)

```python
result = vm.iv("y ~ w | x ~ z", data=df, cov_type="HC1")
```

### First-Stage Diagnostics

```python
print(result.first_stage())
#   Variable          F
# 0        x  42.772609

print(f"Cragg-Donald F: {result.cragg_donald_stat:.4f}")
# Cragg-Donald F: 42.7726

print(f"Hansen J: {result.hansen_j_stat:.4f} (p={result.hansen_j_p_value:.4f})")
# Hansen J: 1.7685 (p=0.4131)
```

### Export Results

```python
result.export("iv_results.json")
```

### Latex / HTML

```python
print(result.to_latex())
print(result.to_html())
```

### Stata Comparison

```python
# Stata: ivregress 2sls y w (x = z), robust
result = vm.iv("y ~ w | x ~ z", data=df, cov_type="HC1")
```

### Just-Identified Model

```python
result = vm.iv("y ~ w | x ~ z", data=df)
# Hansen J is NaN (just-identified: L = k = 1)
```

## Limitations

1. **One-way clustering only**: `vm.iv(..., cluster="<col>")` exposes one-way cluster-robust IV standard errors (linearmodels `cov_type="clustered"`). Multi-way clustering is **not** supported for IV-2SLS; for that, use linearmodels directly or another tool.
2. **HAC SEs are available**: `cov_type="HAC"` with `lags` and `time` gives Newey-West (1987) heteroskedasticity- and autocorrelation-robust IV standard errors.
3. **HC0/HC2/HC3 hand-rolled (RESOLVED 2026-07-17)**: Linearmodels collapses HC0/HC2/HC3 to HC1 for IV, so `vm.iv()` now hand-rolls the MacKinnon-White sandwich in `_iv_hc_sandwich` (non-FE path) and matches R `sandwich::vcovHC(type="HC0"/"HC2"/"HC3")` to machine precision. Two formula traps were fixed here (see below): the meat must use the **projected regressors** `Xp = P_Z X`, and the leverage must be `AER::hatvalues.ivreg` with **no lower clip** (R allows slightly negative leverage). FE + HC2/HC3 remains unsupported (D2); HC0 with FE is out of scope.

## HC0/HC2/HC3 IV Sandwich — Source-Confirmed Conventions (2026-07-17)

Reference: R `AER::ivreg` + `sandwich` (`vcovHC`/`estfun.ivreg`/`bread.ivreg`/`hatvalues.ivreg`). Stata `ivregress` has **no** HC0/HC2/HC3 VCE (only `robust`=HC1 and `cluster`), so IV HC0/HC2/HC3 parity is R-reference only (rule 14).

- **Coefficient**: 2SLS, identical for every cov_type (no toggle).
- **Scores (`estfun.ivreg`)**: `residuals * model.matrix(fit, component="projected")` — the **instrument-projected regressors** `Xp = P_Z X`, NOT raw X. Hence meat `Meat = (Xp * sqrt(omega))' (Xp * sqrt(omega))`.
- **Bread (`bread.ivreg`)**: `cov.unscaled * nobs`, where `cov.unscaled = (Xp' Xp)^{-1}` (R `ivreg$cov.unscaled`; note R's `model.matrix(fit)` defaults to the *projected* regressors, so it equals `Xp`, not raw X).
- **Recombination (`sandwich()`)**: `V = (1/n) * bread %*% meat %*% bread` = `(Xp'Xp)^{-1} Meat (Xp'Xp)^{-1}`. `debiased` is a no-op for HC0/HC2/HC3 (R bakes `n/(n-k)` only into HC1).
- **Leverage (`AER::hatvalues.ivreg`)**: `h_ii = diag( X (Xp'Xp)^{-1} X' Z (Z'Z)^{-1} Z' )` — **NOT** `diag(X (Xp'Xp)^{-1} X' P_Z)` (those diverge by up to ~1e-2) and **NOT** `diag(P_Z X (Xp'Xp)^{-1} X' P_Z)`. R's leverage can be slightly **negative** (min observed ≈ -1.23e-3); **do NOT clip the lower bound to 0** — clipping breaks the `1/(1-h)^2` HC3 hardening and pushes HC3 ~2e-6 past the 1e-6 tolerance. Only clip the upper bound (`1 - 1e-12`) to guard the denominator.
- **HC scales**: HC0 = `e²`; HC1 = `e²·n/(n-k)`; HC2 = `e²/(1-h)`; HC3 = `e²/(1-h)²`.
- **Root cause of the prior 1.95e-6 HC3 gap**: (a) meat used raw X instead of Xp, and (b) leverage lower-clipped to 0. Both fixed; HC0/HC2/HC3 now match R to ≤1e-16.
4. **No `predict()`**: `IVResult` does not support `.predict()`. Fitted values are available via `.fitted_values`.
5. **No weak-instrument critical values**: The Cragg-Donald statistic is reported but not compared against Stock-Yogo critical values.
6. **No LIML**: Limited-information maximum likelihood is not implemented.
7. **No GMM-IV extensions**: Continuous-updating GMM, iterated GMM, or optimal-weight GMM for IV are not available (see `vm.gmm()` for linear GMM).
8. **No multiple endogenous equation systems**: Only a single structural equation is supported (no simultaneous-equation systems).
9. **No Context API**: `ctx.iv()` is not available; use `vm.iv()` directly with `data=df`.
10. **No weighted IV**: Weighted 2SLS is not supported.

## References

- @hausman1978
- @hansen1982
- @stockyogo2005

## Formula parsing

`_parse_iv_formula` (shared with `gmm()`) gives each block of `y ~ exog | endog ~ instruments` to formulaic as written, in one joint call, so operators mean the same as in `ols()` and missing values drop the same rows everywhere.

- **Constant.** Only the exogenous block decides. `0` or `- 1` there removes the constant from the regressors and from the instruments, like Stata's `noconstant`. R's `ivreg` would keep it as an instrument unless it is removed on both sides.
- **Endogenous or exogenous** is decided by the block a column comes from. A regressor listed in both blocks is endogenous.
- **Fixed-effects path.** pyfixest receives the evaluated columns under placeholder names (`_vm_x0`, ...), because labels such as `C(g)[T.b]` would be parsed again as formulas. The labels are restored afterwards.

**Root cause of the error up to 2.0.1.** The string was split on `+ - * /` and joined with `+`, which changed `I(w**2)` into `I(w + 2)`, and endogenous columns were found by comparing names, which missed `C(x)`. Checked in `tests/r/tests/test_r_iv_formula.py` against `AER::ivreg`, and by hand on 2027-01-01 against stored Stata `ivreg2, noconstant` output from the R package `ivreg2r` (gaps below 1e-15).

## Singleton groups with fixed effects

Entities observed once are kept (`fixef_rm="none"` in pyfixest, which drops them by default). They do not affect the coefficients, but they count in N, the number of groups and the number of clusters. Stata `xtivreg, fe` keeps them: the `nlswork` example in [XT] xtivreg reports a minimum of 1 observation per group, N = 19,007 and 14,869 residual degrees of freedom. `fe` keeps them too. R `fixest` 0.14.2 drops them by default and keeps them with `fixef.rm = "none"`, which is the setting used for the R fixture.

Residuals and fitted values are labelled by position, so no row may be dropped between parsing and fitting. Up to 2.0.1 pyfixest dropped the singletons and every later row was given another row's residual.

## Weights

`weights=` fits 2SLS on `sqrt(w) * (y, X, Z)`, constant included, with weights scaled to average 1. Residuals and fitted values are returned on the original scale. Checked against `AER::ivreg(weights=)` in `tests/r/tests/test_r_iv_weights.py`, and by hand on 2027-01-02 against Stata `ivregress 2sls [aw=], cluster()` output recorded in the tests of the R package `ShiftShareSE` (Autor, Dorn and Hanson 2013: -0.7460301 (0.0680391) and -0.5963601 (0.0987739), all digits equal). With fixed effects the weights go to pyfixest and every statistic (residual variance, first stage, Sargan) is weighted; checked against `fixest::feols(weights=)` in `tests/r/tests/test_r_fe_weights.py`. fixest 0.14.2 itself returns a negative Sargan statistic with weights, so that one is checked against its definition.
