# verimetrics examples

Runnable, self-contained quickstart scripts demonstrating the
[verimetrics](https://github.com/qmanhbeo/verimetrics) applied-micro
econometrics API. Every script generates its own small synthetic dataset
(numpy / pandas) — **no Stata or R subprocess is invoked** (per project
Standard of Practice rule 24).

The project's thesis is machine-precision parity with Stata and R
(numeric tolerance ≤ 1e-6 on point estimates, standard errors, and
associated quantities). These examples focus on *usage*; see the
methodology notes for parity proofs. They do not independently verify
parity — run the test suite for that.

## Run

From the repo root:

```bash
python examples/ols_fe.py
python examples/poisson.py
python examples/tobit.py
python examples/ordered.py
python examples/nbreg.py
python examples/diagnostics.py
```

Each script fits a model, prints a `summary()`-style table, and shows
the relevant robust / cluster standard errors.

## What each script shows

| Script | Model | Key API | SE demonstrations |
| --- | --- | --- | --- |
| `ols_fe.py` | OLS + two-way fixed effects | `vm.ols`, `vm.fe` | `vcov="HC1"` (robust), `cluster="firm"`, `fixed_effects=["firm","year"]` (multi-way) |
| `poisson.py` | Poisson / PPML | `vm.poisson` | `vcov="HC1"`, `cluster="firm"`, `convention="stata"` (the default) |
| `tobit.py` | Tobit (censored normal) | `vm.tobit` | `vcov="iid"`/`"HC1"`, `cluster="group"`; censoring via `left=` |
| `ordered.py` | Ordered logit | `vm.ologit` | `vcov="iid"`/`"HC1"`; 3+ level ordered `y` |
| `nbreg.py` | Negative binomial | `vm.nbreg` | `dispersion="const_stata"`, `vcov="HC1"`, `cluster="group"` |
| `diagnostics.py` | Influence | `result.dfbetas(backend="stata_r")` | standardized DFBETAS on a small OLS fit |

## Notes on the API used

- **Fixed effects require fixed effects.** `vm.poisson` requires
  `fixed_effects=` (or `entity=`/`time=`); `vm.fe` requires
  `entity=`/`time=` or `fixed_effects=`.
- **DFBETAS** is exposed as a result method `result.dfbetas(backend=...)`,
  not as a top-level `vm.dfbetas` import.
- **`convention`** on `vm.poisson` / `vm.nbreg` selects the
  small-sample convention: `"stata"` (default, Stata `ppmlhdfe` / `nbreg`)
  or `"r"` (R fixest). Point estimates are identical either way.
- Overdispersion in `vm.nbreg`: `dispersion="const"` (NB2), `"mean"`
  (NB1), or `"const_stata"` (Stata `nbreg, dispersion(constant)`, pooled
  only).

See `verimetrics/__init__.py` for the full export list.
