# Tutorial: Difference-in-Differences

verimetrics covers static (two-way) DiD, event studies, and staggered adoption
with the Callaway-Sant'Anna, Sun-Abraham and Gardner estimators. Every code
block runs as written, in order.

## 1. Setup: a two-period design

```python
import numpy as np
import pandas as pd
import verimetrics as vm

rng = np.random.default_rng(7)
n = 400
firm = np.repeat(np.arange(100), 4)
year = np.tile([2019, 2020, 2021, 2022], 100)
treat = (firm % 2 == 0).astype(int)
post = (year >= 2021).astype(int)
tau = 1.5
y = 1.0 + 0.5 * post + 0.3 * treat + tau * treat * post + rng.normal(size=n)

df = pd.DataFrame({"firm": firm, "year": year, "treat": treat,
                   "post": post, "y": y})
```

## 2. Static (two-way) DiD

```python
res = vm.did("y ~ treat*post", data=df,
             treatment="treat", post="post", cluster="firm")
res.tidy()            # the treat:post row is the ATT
```

## 3. Event study (leads and lags)

`event_study()` reads a relative-time column named `{treatment}_event_time`
and builds one dummy per period, leaving out `omitted_period` (the period
before adoption, by default) as the baseline.

```python
df["treat_event_time"] = df["year"] - 2021     # 2019..2022 -> -2..1
es = vm.event_study("y ~ 1", data=df, treatment="treat", post="post",
                    omitted_period=-1, cluster="firm")
es.tidy()                  # one coefficient per relative period
es.event_coefficients      # period, estimate, conf_low, conf_high
```

## 4. Staggered adoption: Callaway and Sant'Anna

With rolling treatment timing, two-way fixed effects mixes good and bad
comparisons. `did_cs()` (Stata `csdid`, R `did`) estimates group-time ATTs and
aggregates them. Give it the first treated period per entity with `cohort=`
(0 or missing for never treated), or a 0/1 `treatment=` indicator.

```python
periods = [2015, 2016, 2017, 2018, 2019, 2020]
sfirm = np.repeat(np.arange(80), 6)
time = np.tile(periods, 80)
first = np.where(sfirm % 4 == 0, 2017,
         np.where(sfirm % 4 == 1, 2018,
         np.where(sfirm % 4 == 2, 2019, 0)))     # 0 = never treated
treated = ((first > 0) & (time >= first)).astype(int)
ys = 1.0 + 0.4 * (time - 2015) + 1.5 * treated + rng.normal(size=len(sfirm))

sdf = pd.DataFrame({"firm": sfirm, "time": time, "first": first,
                    "treat": treated, "y": ys})

res_cs = vm.did_cs(sdf, outcome="y", entity="firm", time="time", cohort="first")
print(res_cs.summary())     # overall ATT and the event-study path
res_cs.att                  # overall ATT
res_cs.tidy()               # group-time ATTs: term, estimate, std_error, ...
dyn = res_cs.aggte(type="dynamic")   # event-time aggregation
dyn.tidy()
```

Standard errors are clustered on the entity (influence-function based, as
`csdid`). `did_cs(..., vcov="HAC", lags=L)` is an experimental project
convention without a Stata or R reference and warns when used.

## 5. Sun and Abraham (interaction-weighted)

`did_sa()` (R `fixest::sunab()`) needs the cohort (first treated period, NaN
for never treated) and the calendar period.

```python
sdf["cohort_sa"] = sdf["first"].replace(0, np.nan)
res_sa = vm.did_sa(
    sdf, outcome="y", cohort="cohort_sa", period="time",
    ref_period=-1, entity="firm", time="time", cluster="firm",
)
res_sa.att             # overall ATT (cohort-weighted)
res_sa.att_se
res_sa.period_coefs    # relative-period aggregates
res_sa.cohort_coefs    # cohort-specific ATTs
```

## 6. Gardner (two-stage)

`did_gardner()` (R `did2s`) fits the fixed effects on untreated observations
only, then regresses the residualised outcome on the treatment.

```python
res_g = vm.did_gardner(
    sdf, outcome="y",
    first_stage="0 + C(firm) + C(time)",
    second_stage="treat",
    treatment="treat",
    cluster="firm",
)
res_g.att
res_g.att_se
res_g.tidy()
```

## 7. Parity note

- `did()` matches Stata's two-period `regress y i.treat##i.post` and R's
  `fixest::feols(y ~ treat*post)`.
- `did_cs()` matches R `did::att_gt` / `aggte` and Stata `csdid` on the
  aggregated ATT and its standard error.
- `did_sa()` matches R `fixest::sunab()` (0.14.2); `did_gardner()` matches R
  `did2s` (1.2.1, analytic standard errors). Neither has a Stata reference
  (Stata's `eventstudyinteract` has different defaults).

All at 1e-6 against committed reference output.
