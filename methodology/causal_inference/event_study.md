---
method: event_study
aliases:
  - dynamic difference-in-differences
  - relative-time event study
category: causal_inference
api:
  - vm.event_study()
context_api:
  - ctx.event_study()
problem: dynamic treatment effects
estimator: least squares on relative-time dummies, one period held out
stata_equivalent:
  - regress y ib(#).event_time
r_equivalent:
  - fixest::feols(y ~ i(event_time, ref = #))
status: mature
tier: 2
references: []
---

# Event study — relative-time dummies

> **Estimator summary**: regresses the outcome on one dummy per period
> relative to treatment, with one period (`omitted_period`, default -1) held
> out as the baseline.

## Sample

The dummies come from the column `"{treatment}_event_time"`. Rows where that
column is missing are dropped with a `RowsDroppedWarning`, so units that are
never treated (and carry no event time) are **not** used as controls: the
estimates compare periods within treated units. This is what the Stata and R
parity fixtures (`tests/stata/generate-fixtures/event_study.do`,
`tests/r/generate-fixtures/event_study.R`) encode. To use never-treated units
as controls, give them an event time and fixed effects, or use `did_sa()`,
`did_cs()` or `did_gardner()`.

## Baseline period

`omitted_period` must be one of the event times in the data. Earlier versions
silently held out the first period when it was not, so the coefficients were
relative to another period than the one asked for. It now raises
`SpecificationError`, as Stata's `ib(#).` and fixest's `i(ref = #)` refuse a
base level that is not in the data. Test
`tests/non_stata_nor_r/test_event_study.py::test_missing_omitted_period_raises`.
