# Negative Binomial Regression in Python — Stata `nbreg` / R `fixest::fenegbin` / `glm.nb` Parity

`verimetrics` implements **negative binomial regression** via `vm.nbreg()`,
hand-rolled inside the HDFE demeaning core (the same alternating-projections
IRLS engine that powers `vm.poisson`). There is **no `pyfixest.fenegbin`** in
pyfixest 0.60.0 and **Stata's base `nbreg` has no fixed-effect absorption** (Stata
NB-FE lives only in `xtnbreg, fe`), so we could not wrap an external package and
had to implement NB1/NB2 directly. This note records the mathematics, the
cross-tool convention crosswalk — especially the **Stata `constant` vs `mean`
dispersion divergence** — and runnable commands, so future sessions do not
re-derive them (standing rules 13, 16, 20).

---

## 1. The model

For a count outcome `y_i ≥ 0` (`i = 1…N`), regressors `x_i`, and optional fixed
effects `α_{g(i)}`, the conditional mean is `μ_i = exp(x_i'β + α)`. The negative
binomial arises as a gamma-Poisson mixture that relaxes the Poisson `Var = E`
assumption. Two variance structures are supported:

| `dispersion` | Name | Variance `Var(y_i | x_i)`            | Stata `nbreg` flag |
|--------------|------|--------------------------------------|--------------------|
| `"const"`    | NB2  | `μ + α·μ²`  (DEFAULT)                | `dispersion(mean)` |
| `"mean"`     | NB1  | `μ·(1 + α)`                          | `dispersion(mean)` |
| `"const_stata"` | NB2 (Stata `constant`) | `μ·(1 + δ)`, `δ = exp(lndelta)` | `dispersion(constant)` |

`α > 0` is the **overdispersion** parameter (Stata `e(alpha)`). We additionally
report `lnalpha = log(α)` (Stata `e(lnalpha)`) and `theta = 1/α` (R
`glm.nb` / `fixest::fenegbin` `theta`, the NB2 size parameter).

### 1.1 Likelihood (NB2, gamma mixture)

```
ℓ_i = (1/α)·log( (1/α)/(1/α + μ_i) )
      + y_i·log( μ_i / (1/α + μ_i) )
      + logΓ(y_i + 1/α) − logΓ(1/α) − logΓ(y_i + 1)
```

### 1.2 Likelihood (NB1, Hilbe)

```
ℓ_i = y_i·log(μ_i) − (y_i + 1/α)·log(μ_i + α)
      + (1/α)·log(α) + logΓ(y_i + 1/α) − logΓ(1/α) − logΓ(y_i + 1)
```

### 1.3 Estimation

* **Pooled** (`fixed_effects=None`): joint MLE of `(β, α)` by BFGS (Nelder-Mead
  fallback) on the negative log-likelihood — exact to machine precision.
* **Fixed effects**: GLM IRLS with `W_i = μ_i² / Var(μ_i)`, working response
  `z_i = η_i + (y_i − μ_i)/μ_i`, and the FE absorbed by **iterative
  within-demeaning** (Gauss-Seidel alternating projections) of the weighted
  design. `α` is profiled out by 1-D Brent maximization of the NB
  log-likelihood at each outer iteration.

---

## 2. Standard errors — the convention crosswalk (ROOT CAUSE, rule 16)

Point estimates from `vm.nbreg(const)` (NB2 gamma mixture) agree with **both**
R `glm.nb` / `fixest::fenegbin` **and** Stata `nbreg, dispersion(mean)` to
`< 1e-9` on this dataset (mean `μ ≈ 1.1`, so NB1 ≈ NB2). The **standard errors**
and the **`dispersion(constant)` MLE** do NOT agree across tools. Two genuine
divergences:

### 2.1 Stata `dispersion(constant)` is a Stata-specific NB2 MLE — now reproduced

Stata `nbreg`'s two dispersion settings are **different models with different
MLEs**, not just different SE conventions:

| Stata setting        | Coef x1  | Overdispersion | LogLik   |
|----------------------|----------|----------------|----------|
| `dispersion(mean)`   | 0.492896 | alpha = 1.0563 | -836.538 |
| `dispersion(constant)` | 0.414535 | delta = 1.2636 | -842.203 |

`vm.nbreg(dispersion="const")` is the **textbook NB2 gamma mixture** (Var =
`μ + α·μ²`), which reproduces Stata `dispersion(mean)` point estimates exactly
(x1 = 0.492896, α = 1.0563, ll = -836.538) and equals R `glm.nb` /
`fixest::fenegbin`. It does **NOT** reproduce Stata's `dispersion(constant)`.

`vm.nbreg(dispersion="const_stata")` reproduces Stata's `dispersion(constant)`
(Var = `μ·(1 + δ)`, `δ = exp(lndelta)`, source `nbreg_al.ado`): x1 = 0.414535,
δ = 1.2636, ll = -842.203 — matched to machine precision. This is a
**source-confirmed, model-level divergence**, now exposed as a toggle
(rule 15) rather than dropped. `const_stata` is **pooled-only** (Stata base
`nbreg` has no FE); requesting fixed effects with `const_stata` raises
`NotImplementedError`. The default stays textbook NB2 (`"const"`) because that
is what R `fixest` (the FE reference) and `MASS::glm.nb` use.

### 2.2 Non-clustered (OIM) SEs: Stata vs R/oe — now reproducible

Stata `nbreg` non-clustered SEs use the inverse of the **full observed-information
Hessian** (beta + overdispersion aux jointly), not the GLM-style
`inv(X' W X)` bread that R `glm.nb` / `oe` use. This diverges from R/oe OIM:

| Coef | verimetrics / R glm.nb (OIM) | Stata `dispersion(mean)` (full OIM) |
|------|---------------------|-------------------------------------|
| SE x1 | 0.061023            | 0.060959 (≈1e-4 off)                |
| SE x2 | 0.057102            | 0.059624 (**~4% off**)              |

This is now **recoverable** for `dispersion in ("const", "const_stata")` via
`vcov_backend="stata"`, which wraps Stata's robustified OIM bread
(`_nb_oim_bread`, inverse of the full observed-information Hessian). The
cluster-robust (`CRV1`) SE — the standard NB use case — is also matched through
the same toggle and is the validated deliverable. Default `"fixest"` keeps R
`glm.nb` OIM parity at `1e-6`.

### 2.3 `vcov_backend` toggle (rule 15)

`vm.nbreg` exposes **`vcov_backend`**, mirroring `vm.poisson`:

* **`"fixest"` (DEFAULT)** — `k_adj=True, G_adj=True`. Matches R `fixest`
  (and `glm.nb` OIM) to `1e-6`.
* **`"stata"`** — `k_adj=False, G_adj=True, k_fixef="none"` (ppmlhdfe-style).
  For `dispersion in ("const", "const_stata")` the bread is replaced by Stata's
  full observed-information Hessian (`_nb_oim_bread`) for both nonrobust and
  robust/cluster SEs, so point estimates match Stata `nbreg` to `≤1e-6`.
  Point estimates, deviance, and log-likelihood are identical across toggles.

---

## 3. Verified numbers (probe: N=600, 30 firms × 4 years, NB2 overdispersed)

| Quantity                          | `vm.nbreg`        | Stata `nbreg`        | R `glm.nb` / `fenegbin` |
|-----------------------------------|--------------------|----------------------|-------------------------|
| Pooled NB2 x1                     | 0.492896           | `disp(mean)` 0.492896 | `glm.nb` 0.492896       |
| Pooled NB2 x2                     | −0.207754          | `disp(mean)` −0.207754| `glm.nb` −0.207754      |
| Pooled NB2 alpha / theta          | 1.0563 / 0.9467    | `disp(mean)` α=1.0563 | θ=0.9467                |
| Pooled NB2 LL                     | −836.538082        | `disp(mean)` −836.538 | `glm.nb` −836.538082    |
| FE NB2 x1 (firm+year)             | 0.499680           | — (no FE in base)     | `fenegbin` 0.499680     |
| FE NB2 x2                         | −0.250800          | —                    | `fenegbin` −0.250800    |
| FE NB2 theta / LL                 | 1.78751 / −771.784 | —                    | `fenegbin` 1.787512 / −771.784 |
| Stata `disp(constant)` x1 / delta | 0.414535 / 1.2636 (`const_stata`) | 0.414535 / 1.2636    | —                       |

All `oe` ↔ reference numbers are asserted at `atol=1e-6` (rule 2). The former
Stata constant-dispersion MLE and Stata OIM SE divergences (§2.1, §2.2) are now
reproduced exactly via the `dispersion="const_stata"` and
`vcov_backend="stata"` toggles — both are covered by passing tests, never
loosened.

---

## 4. Usage (Stata-manual style)

```python
import verimetrics as vm

# Pooled NB2 (default) — matches R glm.nb / Stata nbreg, dispersion(mean)
r = vm.nbreg("y ~ x1 + x2", data=df)
r.tidy(); r.summary()
r.alpha()          # overdispersion alpha (Stata e(alpha))
r.lnalpha()        # log(alpha)
r.theta()          # 1/alpha (R glm.nb / fenegbin theta)
r.irr()            # incidence-rate ratios exp(beta)
r.margins()        # AME on count scale
r.predict()        # fitted conditional means

# Pooled NB1
r1 = vm.nbreg("y ~ x1 + x2", data=df, dispersion="mean")

# Stata nbreg, dispersion(constant) MLE (== Stata to machine precision)
rc = vm.nbreg("y ~ x1 + x2", data=df, dispersion="const_stata")

# Stata nbreg non-clustered OIM SEs (full observed-information Hessian)
rc_se = vm.nbreg("y ~ x1 + x2", data=df, dispersion="const_stata",
                 vcov_backend="stata")

# NB2 with fixed effects (matches R fixest::fenegbin) + cluster-robust SEs
rfe = vm.nbreg("y ~ x1 + x2", data=df, fixed_effects=["firm", "year"],
               cluster="firm")
rfe_stata = vm.nbreg("y ~ x1 + x2", data=df, fixed_effects=["firm", "year"],
                     cluster="firm", vcov_backend="stata")
```

Reference equivalents:

```stata
* Pooled NB2 (== verimetrics default, textbook/R convention)
nbreg y x1 x2, dispersion(mean)
```

```r
library(fixest); library(MASS)
fenegbin(y ~ x1 + x2 | firm + year, data = df)   # FE NB2
glm.nb(y ~ x1 + x2, data = df)                   # pooled NB2
```

---

## 5. References

- Hilbe, J.M. (2011). *Negative Binomial Regression* (2nd ed.). Cambridge.
- Cameron, A.C. & Trivedi, P.K. (2013). *Regression Analysis of Count Data*.
- StataCorp. *Stata Base Reference Manual*, `[R] nbreg`.
- Bergé, L. (2018). `fixest::fenegbin` (R).
- Venables, W.N. & Ripley, B.D. (2002). *Modern Applied Statistics with S*
  (`MASS::glm.nb`).

## Pooled fit: BFGS "precision loss" is not a failure

**Bug found (NMES 1988 doctor visits, Zeileis, Kleiber and Jackman 2008).** The
pooled fit runs BFGS on the joint likelihood with `gtol=1e-10`. On samples of a
few thousand rows the log-likelihood is large (about -12,000) and BFGS stops
with "Desired error not necessarily achieved due to precision loss" *at* the
optimum. The code took that as failure and replaced BFGS's point by a
Nelder-Mead run from zero, which exhausted its evaluations far from the MLE, and
returned that, with no warning. On the NMES data (4,406 rows) NB2 gave
log-likelihood -12242.4 and `hosp` 0.287 instead of glm.nb's -12170.6 and 0.218;
on six simulated samples of the same size every fit was wrong.

Now every finite candidate is kept and the best likelihood wins, and the winner
is polished the way `MASS::glm.nb` fits: alternate the likelihood-maximizing
`alpha` given the means with IRLS for `beta` given `alpha`, keeping a step only
if the likelihood does not fall. Test
`tests/non_stata_nor_r/test_nbreg_r_reference.py` (R fixture `nbreg_pooled.R`,
4,400 rows).

## Weights in the variance

`nbreg(weights=...)` maximizes the weighted log-likelihood, and the variance has
to weight the same way: the information `sum w_i mu_i^2/V_i x_i x_i'`, the
scores `w_i (y_i - mu_i) mu_i/V_i x_i` (R `glm.nb(weights=)`, `sandwich()`),
and, for the Stata convention, the observed Hessian of the weighted
log-likelihood. **Bug found:** the variance code used weight 1 for every
observation, so weighted fits reported the standard errors of an unweighted
fit (0.0642 instead of glm.nb's 0.0585 on a simulated example). Fixed; tests
`test_weighted_nb2_standard_errors_use_the_weights` (R fixture
`nbreg_weights.R`) and `test_weighted_nb2_stata_oim_is_the_weighted_hessian`
(finite-difference Hessian).
