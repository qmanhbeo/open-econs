---
method: arellano_bond
aliases:
  - Arellano-Bond
  - difference GMM
  - dynamic panel GMM
  - AB GMM
category: linear
api:
  - vm.abond()
context_api:
  - ctx.abond()
  - PanelContext.abond()
problem:
  - dynamic panel bias
  - endogenous lagged dependent variables
  - unobserved individual effects in dynamic panels
estimator: Arellano-Bond (1991) difference GMM
stata_equivalent:
  - xtabond2
r_equivalent:
  - plm::pgmm
status: mature
tier: 1
references:
  - arellano_bond1991
  - arellano_bover1995
  - blundell_bond1998
  - windmeijer2005
  - roodman2009
---

# Arellano-Bond Dynamic Panel GMM (Difference GMM) in Python — Stata `xtabond2` / R `plm::pgmm` Parity

> **Estimator summary**: verimetrics implements the Arellano-Bond (1991) difference GMM estimator and the Blundell-Bond (1998) system GMM estimator for dynamic panel models, supporting collapsed instruments, one-step/two-step estimation, Windmeijer (2005) corrected standard errors, Hansen J overidentification tests, and Arellano-Bond AR(1)/AR(2) serial-correlation tests. All four system-GMM flavors (one/two-step × robust/non-robust) match Stata `xtabond2` 3.7.2 AR tests to < 1e-7.

## Overview

Arellano-Bond GMM estimates a dynamic panel model where the lagged dependent variable appears as a regressor:

$$
y_{it} = \alpha y_{i,t-1} + x_{it}'\beta + \mu_i + \epsilon_{it}
$$

The presence of the individual fixed effect $\mu_i$ creates the classic **Nickell bias**: the demeaned lagged dependent variable is correlated with the demeaned error term because both contain overlapping observations of $\epsilon$. This bias shrinks with T but does not disappear in short panels (Nickell 1981).

verimetrics implements first-difference GMM (the original Arellano-Bond 1991 estimator), removing $\mu_i$ by first-differencing and using deeper lags of the dependent variable and predetermined regressors as GMM instruments. The estimator wraps a shared GMM core (`_gmm_core.estimate_gmm`) with the Arellano-Bond-specific first-difference weighting matrix $H = M'M$ and a `sig2_scale = 0.5` normalization.

**System GMM** (Arellano-Bover 1995 / Blundell-Bond 1998): `vm.abond(..., system=True)` stacks the equation in levels below the differenced one. Both share one implementation (`_dynamic_gmm`), so every option works in both: any regressors and lags, collapsed or full instruments, gaps and missing values.

- Each GMM-style variable also instruments the level equation, with its first lagged *difference*: for a range that starts at lag `a`, the difference at `t - a + 1`. Deeper differences are redundant given the differenced equation.
- A strictly exogenous regressor serves in both equations, in two separate columns. `exogenous={"C(year)": "level"}` restricts it, as `iv(, equation(level))`. xtabond2's plain `iv(x)` is a third choice, one stacked column, which is not offered.
- The constant exists only in levels.
- With iid level errors, the one-step weight is $Z'HZ = U'U$, where $U$ collects the coefficient of each $\epsilon_{it}$: $+Z$ at $t$ and $-Z$ at $t-1$ for a differenced row, $+Z$ at $t$ for a level row. This gives the coupled $H = \begin{bmatrix} MM' & M \\ M' & I \end{bmatrix}$ without forming it.
- `n_obs` is the number of level equations, as `e(N)`.

## Mathematical Formulation

### Dynamic Panel Model

Consider a balanced or unbalanced panel of $N$ entities observed over $T_i$ periods:

$$
y_{it} = \sum_{s=1}^{L} \alpha_s y_{i,t-s} + x_{it}'\beta + \mu_i + \epsilon_{it}, \quad t = 1, \dots, T_i
$$

where:
- $y_{it}$ is the scalar outcome
- $\alpha_s$ are autoregressive coefficients (up to `lags=L` lags)
- $x_{it}$ is a $k \times 1$ vector of time-varying regressors
- $\mu_i$ is the unobserved individual fixed effect
- $\epsilon_{it}$ is the idiosyncratic error, assumed serially uncorrelated under the null

Standard within-group estimation (entity demeaning) is inconsistent because:

$$
\text{Cov}(y_{i,t-1} - \bar{y}_i, \epsilon_{it} - \bar{\epsilon}_i) \neq 0
$$

This is the **Nickell bias**: the within transformation creates a mechanical correlation between the transformed lagged dependent variable and the transformed error. The bias is $O(1/T)$ and can be severe for small T.

### First-Difference Transformation

verimetrics removes $\mu_i$ via first-differencing rather than within-demeaning:

$$
\Delta y_{it} = \sum_{s=1}^{L} \alpha_s \Delta y_{i,t-s} + \Delta x_{it}'\beta + \Delta \epsilon_{it}, \quad t = L+2, \dots, T_i
$$

where $\Delta y_{it} = y_{it} - y_{i,t-1}$.

The first difference eliminates $\mu_i$ but introduces a new endogeneity problem: $\Delta y_{i,t-1} = y_{i,t-1} - y_{i,t-2}$ is correlated with $\Delta \epsilon_{it} = \epsilon_{it} - \epsilon_{i,t-1}$ through the $\epsilon_{i,t-1}$ term present in both. OLS on the first-differenced equation is therefore also inconsistent.

### Moment Conditions (Arellano-Bond Instruments)

Arellano and Bond (1991) propose using deeper lags of the dependent variable as instruments for the differenced equation. Under the assumption that $\epsilon_{it}$ is serially uncorrelated:

$$
E[y_{i,t-s} \, \Delta\epsilon_{it}] = 0 \quad \text{for } s \ge 2, \; t = 3, \dots, T_i
$$

These moment conditions exploit the fact that $y_{i,t-2}$ and earlier lags are correlated with $\Delta y_{i,t-1}$ (instrument relevance) but uncorrelated with $\Delta \epsilon_{it}$ (instrument exogeneity), provided the $\epsilon_{it}$ are not serially correlated.

For predetermined regressors $x_{it}$ (regressors correlated with past errors but not future errors):

$$
E[x_{i,t-s} \, \Delta\epsilon_{it}] = 0 \quad \text{for } s \ge 1
$$

For strictly exogenous regressors, the full vector of differences is available:

$$
E[\Delta x_{it} \, \Delta\epsilon_{it}] = 0
$$

### GMM Estimator

Let $Y$ be the stacked vector of $\Delta y_{it}$ (usable equations only), $X$ the stacked regressor matrix of differenced lags and differenced $x$ variables, and $Z$ the stacked instrument matrix. The GMM estimator minimises:

$$
\hat{\theta} = \arg\min_\theta \; g(\theta)' W g(\theta), \quad g(\theta) = Z'(Y - X\theta)
$$

where $W$ is the weighting matrix and $g(\theta)$ are the sample moment conditions.

**One-step estimator**: $W = (Z'HZ)^{-1}$ where $H = M'M$ is the first-difference operator matrix (tridiagonal with 2 on the diagonal and -1 on the off-diagonals). This weighting is optimal under conditional homoskedasticity.

**Two-step estimator**: $W = \left( \sum_i Z_i' \hat{e}_{1i} \hat{e}_{1i}' Z_i \right)^{-1}$ where $\hat{e}_{1i}$ are the one-step residuals. The two-step estimator is asymptotically efficient under heteroskedasticity.

## Implementation Details

### One-Step Weighting Matrix ($H$)

The first-difference operator $M$ maps levels to differences: $\Delta y = M y$. For a single entity with $T_i$ periods, $M$ is $(T_i - 1) \times T_i$ with $M[j,j] = -1$, $M[j,j+1] = 1$, and the first row zeroed. The $H = M'M$ matrix is:

$$
H = \begin{pmatrix}
0 & 0 & 0 & \dots \\
0 & 2 & -1 & \dots \\
0 & -1 & 2 & \dots \\
\vdots & \vdots & \vdots & \ddots
\end{pmatrix}
$$

`_difference_gmm` forms $Z'HZ$ directly, without the dense $H$: 2 on the diagonal
and -1 between **consecutive periods** of the same entity. Two equations on either
side of a gap are not adjacent, so their entry is 0.

The one-step weight is $A_1 = (Z'HZ)^{-1}$. When instruments are linearly dependent
(time dummies, a regressor that never changes in some period) $Z'HZ$ is singular and
`sym_ginv` takes a generalised inverse on the matrix scaled to a unit diagonal. The
one-step estimates do not depend on which generalised inverse is used.

### Two-Step Weighting Matrix ($S$)

The per-entity moment outer product from one-step residuals $e_{1i}$:

$$
S = \sum_{i=1}^N Z_i' e_{1i} e_{1i}' Z_i
$$

This is the optimal weighting matrix under arbitrary heteroskedasticity (Hansen 1982). The two-step weight is $A_2 = S^{-1}$ (`_gmm_core.py:141-144`).

The same $S$ matrix also serves as the middle of the one-step robust sandwich (`V1robust` in `_gmm_core.py:139-141`); this mirrors xtabond2's Mata source (Mata 450-464).

### Standard Errors and Windmeijer Correction

| Configuration | Variance formula | Notes |
|---|---|---|
| One-step, `vcov="iid"` | $\hat{\sigma}^2 (X'Z A_1 Z'X)^{-1}$ | Classical one-step; sig2 scaled by 0.5 |
| One-step, `vcov="robust"` | $V_1 (Z'ZSZ'Z) V_1$ multiplied by small-sample factor | Sandwich from same $S$; $V_1 = (X'Z A_1 Z'X)^{-1}$ |
| Two-step, `vcov="iid"` | $(X'Z A_2 Z'X)^{-1}$ | Classical two-step |
| Two-step, `vcov="robust"` | $V_{2,\text{robust}}$ | **Windmeijer-corrected** |

The **Windmeijer (2005) correction** addresses the downward bias in two-step standard errors when the number of instruments is large. It adds a correction term $D$ that accounts for the variability of the two-step weighting matrix:

$$
V_{2,\text{robust}} = V_2 + D \cdot V_{1,\text{robust}} \cdot D' + 2 D V_2
$$

where $D = V_2 (X'Z A_2) \sum_i (Z_i' e_{1i} e_{1i}' Z_i) \cdot X'Z A_2 + \text{outer}(Z_i' e_{1i}, A_2 Z_i' X_i)$ per xtabond2's Mata 510-523.

The Windmeijer correction is **only** applied when `step="two-step"` and `vcov="robust"`. When `vcov="iid"` for two-step, the conventional two-step variance $V_2$ is used (which is known to be downward-biased in finite samples).

### Small-Sample Correction

With `small=True` (the default) verimetrics applies the multipliers of xtabond2's
`small` option (Mata lines 562-565). `small=False` leaves them out, which is
**xtabond2's own default**:

| Configuration | Multiplier |
|---|---|
| One-step, `vcov="iid"` | $N_{\text{obs}} / (N_{\text{obs}} - k)$ |
| All other configurations | $((N_{\text{obs}} - 1) / (N_{\text{obs}} - k)) \cdot (N / (N - 1))$ |

The variance is scaled by the branch-specific multiplier. The sig2 estimate is always scaled by $N_{\text{obs}} / (N_{\text{obs}} - k)$.

The residual variance normalization is $\hat{\sigma}^2 = 0.5 \cdot e'e / N_{\text{obs}}$ (the `sig2_scale=0.5` parameter), which reflects the fact that the first-differenced variance is $2\sigma^2_\epsilon$ under homoskedasticity.

### Instrument Construction

The data are laid out on an entity x period grid, so that a lag is a *calendar* lag,
as in Stata after `xtset`. Whole-number times keep their distances in units of their
greatest common divisor; dates and strings are ranked over the periods in the data.

For each GMM-style variable and each lag $k$ in its range, the instrument is the
variable at $t-k$, or 0 where it is not observed (Holtz-Eakin, Newey & Rosen 1988):

- `collapse=True` (default): one column per lag (Roodman 2009).
- `collapse=False`: one column per lag **and period**.

Columns that are zero everywhere are left out. A variable serves as an instrument
wherever *it* is observed, even in a period where another variable is missing.

| Variable | Default range | Stata equivalent |
|---|---|---|
| `y` | `t - 2` and back | `gmm(y, lag(2 .))`, the same as `gmm(L.y, lag(1 .))` |
| non-exogenous regressors | `t - 2` and back | `gmm(x, lag(2 .))` |

`max_iv_lag` is the deepest lag in the default ranges. `gmm_lags`
sets a range by variable, counted from period $t$:

```python
# The moments of Arellano and Bond (1991), x predetermined:
# xtabond2 y L.y x, gmmstyle(y, laglimits(2 .)) gmmstyle(x, laglimits(1 .)) noleveleq
vm.abond("y ~ x", data=df, entity="id", time="t", collapse=False,
         gmm_lags={"y": (2, None), "x": (1, None)})
```

**Until 2.2 the default for `y` started at `t - lags - 2`**, which left out $y_{i,t-2}$,
a valid instrument and usually the strongest one. In 150 simulated panels (N=120,
T=8, lag coefficient 0.6) that gave a mean of 0.51 (sd 0.25); starting at `t - 2`
gives 0.59 (sd 0.08). `gmm_lags={"y": (lags + 2, None)}` restores the old default.

**`gmm(L.y, lag(a b))` counts from `L.y`**: it is `gmm_lags={"y": (a + 1, b + 1)}`.

`n_instruments` is the number of linearly independent instruments, and the Hansen
degrees of freedom are that number minus the number of coefficients.

#### Strictly Exogenous Instruments

Regressors listed in the `exogenous` parameter (analogous to Stata's `iv()`) are instrumented with their own current-period differences:

$$
z = \Delta x_{it} = x_{it} - x_{i,t-1}
$$

These do not expand with depth — one column per exogenous regressor regardless of panel length.

### Diagnostic Tests

#### Hansen J Overidentification Test

When $L > p$ (more instruments than regressors), the Hansen J statistic tests the validity of the overidentifying restrictions:

$$
J = g(\hat{\theta})' A_{\text{used}} \, g(\hat{\theta}) \sim \chi^2_{L-p}
$$

where $A_{\text{used}}$ is $A_1$ after classical one-step estimation (the Sargan test) and $A_2$ otherwise. After **robust one-step** estimation the statistic is that of the two-step estimates, as `xtabond2` reports it: the $A_2$-weighted moments at the one-step estimates have no chi-squared distribution. The degrees of freedom are $\text{rank}(Z) - p$.

For just-identified models ($L = p$), the J statistic is not defined and returned as NaN.

#### Arellano-Bond AR(1) and AR(2) Tests

The AR tests check for serial correlation in the first-differenced residuals, implemented in `_ar_test` (`abond.py:117-204`) mirroring xtabond2's Mata `_ARTests` (lines 1098-1167).

**AR(1)**: First-order serial correlation in $\Delta\epsilon_{it}$ is expected by construction (the difference $(\epsilon_{it} - \epsilon_{i,t-1})$ mechanically correlates with $(\epsilon_{i,t-1} - \epsilon_{i,t-2})$). A significant AR(1) test is normal and expected.

**AR(2)**: Second-order serial correlation in $\Delta\epsilon_{it}$ implies correlation between $\epsilon_{i,t-1}$ and $\epsilon_{i,t-2}$ in levels, which violates the Arellano-Bond moment conditions. A significant AR(2) test (p < 0.05) indicates that the instruments $y_{i,t-2}$ and deeper lags may be invalid.

The test statistic for lag $l$ (one-step non-robust):

$$
\text{AR}(l) = \frac{\sum_i e_i' w_{li}}{\sqrt{\sum_i w_{li}' H w_{li} \cdot \hat{\sigma}^2}}
$$

and for two-step/robust:

$$
\text{AR}(l) = \frac{\sum_i e_i' w_{li}}{\sqrt{\sum_i (e_i' w_{li})^2 + \text{correction}}}
$$

where $w_{li}$ is the lag-$l$ residual vector and the correction term involves $X_i' w_{li}$ and the pre-small-sample variance. The test is asymptotically standard normal.

Both AR(1) and AR(2) are always reported. The implementation reconstructs the full $T$-length residual per entity (with position 0 hard-zeroed), matching Stata's `_ARTests` conventions.

#### System GMM one-step non-robust (`1s_nr`): the `sig2` convention that broke parity

This flavor is the subtle one. For one-step non-robust system GMM, Stata's
`_ARTests` (Mata lines 1110-1165) uses **two different `sig2` values** that do
**not** share the same small-sample multiplier:

* The H-weighted `wHw` and `psiw` terms use the **post**-small `sig2` passed into
  `_ARTests` (Mata line 1111-1112: `H = _H(...) * sig2`, `psit = _H(...) * sig2`).
* The `*pV` (i.e. `V1`) term uses the **pre**-small `sig2` embedded in `V1` at
  Mata line 419 (`V1 = V1 * sig2`), because the small correction at lines 562-566
  multiplies the *local copy* `V` but leaves `*pV` pointing at the original
  `V1` (line 538).

The embedded raw `sig2` is computed at Mata line 417:

```
sig2 = quadcross(e1 :* ErrorEq, e1 :* ErrorEq) / (2 - (orthogonal | h==1)) / wttot
```

where `ErrorEq` (line 201) **zeros out the level-equation residuals**, so only the
difference-equation residuals enter `sig2`. Critically, for system GMM with `h > 1`,
`wttot` (Mata line 342) is `sum(touse[|.\NT|])` — the count of **valid difference
observations** `N_d = N \cdot (T-2)`, **not** the full system row count `N \cdot 2T`.
(The `touse` vector already zeroes invalid rows, so the sum is `N_d`, not `N \cdot T`.)

Therefore:

* `sig2_raw` (embedded in `*pV` / `V1`) = `Σ diff_res² / 2 / N_d`.
* `sig2_post` (used for `H`) = `sig2_raw · N_d / (N_d - k)`.

The OE core (`_gmm_core`) instead computes `sig2_raw = Σ e1² / wttot_full` over
**all** system rows (both diff and level) with no `/2` and no `ErrorEq` zeroing.
To reconcile, `abond()` scales `pV_ar` by the **raw/raw** ratio

```
ratio = (Σ diff_res² / 2 / N_d) / (Σ e1² / wttot_full)
```

and passes `sig2_post` (the post-small value) as the `sig2` argument to
`_ar_test`. The small-mult factor `N_d/(N_d-k)` cancels between numerator and
denominator because both the OE raw `sig2` and Stata's raw `sig2` use the same
`N_d` divisor — only the reported `e(sig2)` (and `H`) carry the post-small
multiplier. This reproduces Stata's `e(ar1)`/`e(ar2)` to < 1e-7.

**Footgun**: do **not** "simplify" the ratio to `sig2_stata / sig2_core`
(post-small over post-small). Although that looks symmetric, `sig2_stata`
post-small uses `N_d/(N_d-k)` while `sig2_core` post-small uses
`wttot_full/(wttot_full-k)`; these multipliers do **not** cancel (different
denominators), and the resulting `pV_ar` over-corrects the AR denominator by
~3%, breaking parity at the 1e-3 level. The raw/raw ratio is required.

### Formula Interface

The `abond()` function uses a standard formulaic formula with entity and time identifiers:

```python
vm.abond("y ~ x1 + x2", data=df, entity="id", time="year")
```

The lagged dependent variable(s) are added automatically based on the `lags` parameter (default 1). The right-hand side lists all additional regressors.

Regressors are partitioned into:
- **GMM-endogenous** (default): all regressors not listed in `exogenous`. Instrumented with their levels from `t-2` back.
- **Strictly exogenous**: regressors listed in `exogenous=[...]`. Instrumented with current differenced values.

### Result Object

Returns an `ArellanoBondResult` (immutable via `BaseModel._freeze()`), defined in `panel_results.py:270-364`:

| Attribute | Type | Description |
|-----------|------|-------------|
| `.coefficients` | `pd.Series` | Coefficient estimates with names `L1.y`, `L2.y`, ..., `<x1>`, `<x2>`, ... |
| `.std_errors` | `pd.Series` | Standard errors (Windmeijer-corrected when `step="two-step"` and `vcov="robust"`) |
| `.z_stats` | `pd.Series` | z-statistics $\hat{\beta} / \text{SE}$ (normal-based) |
| `.p_values` | `pd.Series` | p-values (normal-based) |
| `.conf_int` | `pd.DataFrame` | 95% confidence intervals (normal critical values 1.96) |
| `.step` | `str` | `"one-step"` or `"two-step"` |
| `.lags` | `int` | Number of lags of the dependent variable |
| `.n_entities` | `int` | Number of panel entities $N$ |
| `.n_obs` | `int` | Usable first-differenced equations |
| `.n_instruments` | `int` | Number of instrument columns $L$ |
| `.hansen_j` | `float` | Hansen J chi-squared statistic |
| `.hansen_j_pvalue` | `float` | Hansen J p-value |
| `.hansen_j_dof` | `int` | Hansen J degrees of freedom $L - p$ |
| `.sig2` | `float` | Residual variance estimate $\hat{\sigma}^2$ |
| `.ar1_stat` | `float` | AR(1) test z-statistic |
| `.ar1_pvalue` | `float` | AR(1) p-value |
| `.ar2_stat` | `float` | AR(2) test z-statistic |
| `.ar2_pvalue` | `float` | AR(2) p-value |
| `.call` | `dict` | Captured call arguments |

| Method | Description |
|--------|-------------|
| `.tidy()` | Coefficient table (DataFrame) with Variable, Coef, Std Err, z, P>|z|, 0.025, 0.975 |
| `.summary()` | Pretty-printed results with Hansen J and AR tests |
| `.to_dict()` | Dictionary form of results including step, lags, Hansen, AR tests |

`.predict()` is **not** implemented for `ArellanoBondResult`.

### Available Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `formula` | (required) | Two-sided formula, e.g. `"y ~ x1 + x2"` |
| `data` | (required) | `pd.DataFrame` |
| `entity` | (required) | Column name for panel entity index |
| `time` | (required) | Column name for panel time index |
| `lags` | `1` | Number of own lags of $y$ to include |
| `max_iv_lag` | `None` | Maximum lag depth for instruments (`None` = all available) |
| `step` | `"two-step"` | `"one-step"` or `"two-step"` |
| `exogenous` | `None` | List of strictly exogenous regressors |
| `collapse` | `True` | Collapse instruments (Roodman 2009) |
| `vcov` | `None` (robust) | `"robust"` (Windmeijer-corrected for two-step) or `"iid"` |
| `gmm_lags` | `None` | Lag range of the GMM-style instruments, by variable |
| `small` | `True` | Apply the corrections of xtabond2's `small` option |
| `collinear` | `"drop"` | What to do with collinear regressors |

### Default Behavior

| Parameter | Default | Notes |
|-----------|---------|-------|
| `step` | `"two-step"` | Efficient two-step GMM |
| `vcov` | robust | Windmeijer-corrected for two-step; `"iid"` gives classical SEs |
| `collapse` | `True` | Reduced instrument count (recommended by Roodman 2009) |
| Inference | z-based (normal) | No small-sample t approximation |

### Panel Requirements

- An entity contributes an equation for each period with `lags + 2` consecutive
  observations; entities without one are not counted in `n_entities`
- Unbalanced panels and panels with gaps are supported by difference GMM
- One row per entity and period; repeated ones raise `DataError`

### Missing Data

A period in which a variable is missing gives no equation that needs it, but the other
variables of that period still serve as lags and instruments. A row that is absent and
a row full of missing values give the same result.

### Numerical Checks

- **Invalid step**: raises `ValueError` if `step` is not `"one-step"` or `"two-step"`
- **Invalid lags**: raises `ValueError` if `lags < 1`
- **No usable equations**: raises `ValueError` if no entity has usable equations after filtering
- **Collinear regressors** (after differencing): dropped with a warning, or `collinear='raise'`
- **More instruments than entities**: the two-step weight is singular; a `NumericalWarning` says that the two-step estimates and the Hansen test should not be relied on

## Technical Deviations from Stata xtabond2

| Feature | verimetrics | Stata `xtabond2` |
|---------|------------|-------------------|
| GMM type | Difference + system GMM | Difference + system GMM |
| Default `collapse` | `True` | `False` (full instrument set) |
| Default `vcov` | `"robust"` (Windmeijer for two-step) | classical unless `robust` is given |
| `step` parameter | `"one-step"` / `"two-step"` (default two-step) | `twostep` option (default one-step) |
| `exogenous` syntax | `exogenous=["x1"]` | `iv(x1)` |
| GMM instrument lags | `gmm_lags={"y": (2, None), "x": (1, None)}` | `gmm(y, lag(2 .)) gmm(x, lag(1 .))` |
| AR tests | Always reported | `artests` option (default reported) |
| Small-sample correction | Applied unless `small=False` | Only with the `small` option |
| `h()` bandwidth | Not supported | `h()` option for HAC weighting |
| `nested` option | Not supported | `nested` for iterated GMM starting values |
| `orthogonal` transform | Not implemented | `orthog` option (forward orthogonal deviations) |
| System GMM | `system=True` | `gmmstyle` / level equations |
| `artests` option | Not available (AR always reported) | `artests` / `noartests` |
| `sagan` option | Not available (Hansen always reported) | `sagan` / `nosa` |
| Constant instruments | Included as regressors | `iv()` with `_cons` |
| Inference distribution | z-based | z-based (same) |

## Stata / R Equivalents

### Stata

| verimetrics | Stata | Notes |
|------------|-------|-------|
| `vm.abond("y ~ x", data=df, entity="id", time="t")` | `xtabond2 y L.y x, gmm(y x, lag(2 .) collapse) noleveleq twostep robust small` | The defaults |
| `vm.abond("y ~ x", ..., exogenous=["x"], collapse=False)` | `xtabond2 y L.y x, gmm(y, lag(2 .)) iv(x) noleveleq twostep robust small` | x strictly exogenous, full instrument set |
| `vm.abond("y ~ x + C(year)", ..., step="one-step", exogenous=["C(year)"], collapse=False, small=False, gmm_lags={"y": (2, None), "x": (1, None)})` | `xtabond2 y L.y x yy*, gmmstyle(y, laglimits(2 .)) gmmstyle(x, laglimits(1 .)) ivstyle(yy*) noleveleq robust` | Arellano and Bond's moments, year effects |
| `vm.abond("n ~ w + C(year)", ..., system=True, step="one-step", collapse=False, exogenous={"C(year)": "level"})` | `xtabond2 n L.n w yr*, gmm(L.n, lag(1 .)) gmm(w, lag(2 .)) iv(yr*, equation(level)) robust small` | System GMM |

**Parameter mapping**: Stata's `gmm()` specifies variables and their lag structure as instruments; verimetrics automatically instruments the lagged dependent variable(s) and all non-exogenous regressors with deeper lags. Stata's `iv()` specifies strictly exogenous instruments; verimetrics uses the `exogenous` parameter. `xtabond2` defaults to one-step estimation with the full instrument set, both equations and classical errors; verimetrics defaults to two-step difference GMM with collapsed instruments and robust errors.

### R

| verimetrics | R | Notes |
|------------|---|-------|
| `vm.abond("y ~ x", data=df, entity="id", time="t")` | `plm::pgmm(y ~ lag(y, 1) + x | lag(y, 2:99), data=df, effect="individual", model="twosteps", transformation="d")` | `plm::pgmm` has different defaults and requires explicit instrument specification |

## API Examples

### Default (Two-Step, Collapsed, Robust)

```python
import verimetrics as vm

result = vm.abond(
    "y ~ x",
    data=df,
    entity="entity",
    time="time",
)
print(result.summary())
#           Arellano-Bond Dynamic Panel (difference GMM, two-step)
# ======================================================================
# Dep. Variable:               y
# No. Entities:                120
# No. Observations:            720
# No. Instruments (L):         11
# Lags of dep. var:            1
# Hansen J:                    8.4612 (df=9, p=0.4884)
# AR(1) test:                  -6.4928 (p=0.0000)
# AR(2) test:                  0.7436 (p=0.4571)
# ======================================================================
# Variable     Coef  Std Err         z  P>|z|    0.025    0.975
#     L1.y 0.635240 0.046941 13.532760    0.0 0.543236 0.727244
#        x 0.503641 0.059126  8.518115    0.0 0.387754 0.619528
# ======================================================================
```

### Full Instrument Set

```python
result = vm.abond(
    "y ~ x", data=df, entity="entity", time="time",
    collapse=False,
)
```

### One-Step Estimation

```python
result = vm.abond(
    "y ~ x", data=df, entity="entity", time="time",
    step="one-step",
)
```

### Limiting Instrument Depth

```python
result = vm.abond(
    "y ~ x", data=df, entity="entity", time="time",
    max_iv_lag=4,
)
```

### Strictly Exogenous Regressors

```python
result = vm.abond(
    "y ~ x1 + x2", data=df, entity="entity", time="time",
    exogenous=["x2"],
)
# x2 is instrumented with its own current-period difference
# x1 and L.y are instrumented with deeper lags
```

### Context API

```python
ctx = vm.Context(df)
r1 = ctx.abond("y ~ x", entity="entity", time="time")

pc = vm.PanelContext(df, entity="entity", time="time")
r2 = pc.abond("y ~ x")
```

### Diagnostic Output

```python
print(f"Hansen J = {result.hansen_j:.4f} (p={result.hansen_j_pvalue:.4f})")
print(f"AR(1) = {result.ar1_stat:.4f} (p={result.ar1_pvalue:.4f})")
print(f"AR(2) = {result.ar2_stat:.4f} (p={result.ar2_pvalue:.4f})")
print(f"Number of instruments: {result.n_instruments}")
print(f"sig2 = {result.sig2:.6f}")
```

### Just-Identified Model

```python
# When L == p, Hansen J is returned as NaN (test is not defined)
# This can happen in small panels with few available depths
```

## Limitations

1. **No difference-in-Hansen tests** of subsets of instruments.

2. **Two-step estimation with more instruments than entities** rests on a generalised inverse, and the choice differs between programs, so it need not match `xtabond2`.

3. **No `h()` HAC weighting**: The `h()` bandwidth option for heteroskedasticity-and-autocorrelation consistent weighting in xtabond2 is not supported.

4. **No `nested` iterated GMM**: The `nested` option for iterated GMM starting from the one-step weights is not implemented.

5. **No `orthogonal` transformation**: Forward orthogonal deviations (Arellano-Bover 1995) are not available.

6. **No `artests` option**: AR tests are always reported and cannot be suppressed.

7. **No `sagan` option**: The Hansen J test is always reported.

8. **Two-step estimation on unbalanced panels** is checked against one printed coefficient only; one-step estimation against full printed output: see below.

9. **No `predict()`**: `ArellanoBondResult` does not support `.predict()`.

10. **No bootstrap SEs**: Standard errors are analytic only; bootstrap is not available.

## Stata / R Parity Status (2026-07-17)

- **Stata (`xtabond2`) — COMPLETE.** All 8 flavors (collapsed ×
  non-collapsed × one-step × two-step × robust × non-robust) are asserted to
  ≤1e-6 in `tests/stata/tests/test_stata_abond.py` (40 tests, green). Fixture
  `tests/stata/generate-fixtures/abond.do` + `tests/stata/fixtures/expected/abond.dta`
  (input `tests/stata/fixtures/inputs/df_panel.csv`, 30 entities × 5 periods).
  Stata uses `gmm(L.y, lag(2 4)) iv(x z) nolevel`, i.e. `y` from
  `t-3` to `t-5`, which the tests request with `gmm_lags={"y": (3, 5)}`.
- **R (`plm::pgmm`) — DEFERRED (accepted-incomplete).** R parity is
  intentionally NOT covered. `plm::pgmm` is broken on BOTH installed R versions
  (R 4.6.1 and R 4.5.2; plm 2.6.3/2.6.4/2.6.7 all tested): it errors inside plm
  at `cbind(yX1[[i]], V1)` ("number of rows of matrices must match") for
  `effect="twoways"` and at `cbind(W1[[i]], Z1[[i]])` / `seq_len(TL1-1)` NA for
  `effect="individual"`, reproducible on the canonical `EmplUK` example. R 2.5.0
  is also non-viable (no CRAN packages). Base `plm` (within) works. Root cause
  is a plm library bug (not R-version- or OE-specific). Because Stata `xtabond2`
  parity is complete and abond usage is low, R parity is accepted as deferred
  (see FUTURE_WORK "ABOND R-Parity (DEFERRED)") — not an open todo. If plm is
  later fixed, the recipe to add it: generate `tests/r/fixtures/expected/abond.json`
  from `tests/r/generate-fixtures/abond.R` using two-part formula
  `y | lag(y,-1)+lag(x,0)+lag(z,0) ~ lag(y,-2:-4)+lag(x,0)+lag(z,0)` with
  `effect="twoways", transformation="d"`, and add `tests/r/tests/test_r_abond.py`
  mirroring the 8 Stata flavors.

## Evidence for unbalanced panels

The Stata fixture is a balanced panel of 30 entities and 5 periods, which cannot show
how gaps, missing values or redundant instruments are handled. Before 2.2 they were
handled wrongly: lags were taken by row, so a gap made `y_{t-2}` pass for `y_{t-1}`;
a row with one missing variable lost the others; `collapse=False` stopped with an
`AssertionError` on most unbalanced panels; and a singular $Z'HZ$ was inverted with `np.linalg.inv`,
which returned coefficients around 1e11 for time dummies.

- `tests/non_stata_nor_r/test_abond.py` compares with the estimator written out from
  its definition on a panel with late entrants, gaps and missing values.
- `tests/stata/tests/test_stata_published_abond.py` compares with the xtabond2 output in
  Roodman (2009) on Arellano and Bond's unbalanced panel of 140 firms: two difference-GMM
  models and one system-GMM model, every coefficient and standard error to 1e-6, with the
  AR, Hansen and Sargan tests. Two numbers depend on the 2009 version: the `small` factor
  was N/(N-K+1), and the system Sargan divided `sig2` by the 891 level observations
  instead of the 751 differenced ones (fixed in xtabond2 2.8.3).
- `replication/anrr2019_democracy_growth` matches the 67 Arellano-Bond numbers
  of Table 2 in Acemoglu, Naidu, Restrepo & Robinson (2019), which the authors
  obtained in Stata: 175 countries, 1960-2010, about 2,500 instruments.

## References

- @arellano_bond1991
- @arellano_bover1995
- @blundell_bond1998
- @windmeijer2005
- @roodman2009
