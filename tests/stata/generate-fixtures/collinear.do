*! Collinear-design parity fixture for verimetrics
*! Ground truth = Stata regress and xtreg, fe on a design with an exact
*! linear combination (x3 = x1 + x2), a duplicated regressor (x1d = x1) and a
*! firm-level constant (z, absorbed by firm fixed effects).
*!
*! Records, per case, the coefficient and standard error of every listed
*! regressor.  Stata reports an omitted regressor with b = 0 and se = 0,
*! which pins which one it dropped.
*!
*! Data: tests/stata/generate-inputs/gen_collinear_fixture.py

clear all
set more off
set type double

import delimited "tests/stata/fixtures/inputs/df_collinear.csv", clear
xtset firm year

program define record
    args prefix vars
    foreach v of local vars {
        scalar `prefix'_b_`v' = _b[`v']
        scalar `prefix'_se_`v' = _se[`v']
    }
    scalar `prefix'_n = e(N)
end

regress y x1 x2 x3
record reg123 "x1 x2 x3 _cons"
regress y x1 x3 x2
record reg132 "x1 x3 x2 _cons"
regress y x1 x1d x2
record regdup "x1 x1d x2 _cons"
regress y x1 x2 x3, vce(robust)
record regrob "x1 x2 x3 _cons"
xtreg y x1 x2 z, fe
record xtz "x1 x2 z"
xtreg y x1 x2 x3, fe vce(cluster firm)
record xt123 "x1 x2 x3"

clear
set obs 60
gen str32 name = ""
gen double value = .
local i = 1
foreach c in reg123 reg132 regdup regrob xtz xt123 {
    local vars
    if "`c'" == "reg123" | "`c'" == "regrob" local vars x1 x2 x3 _cons
    if "`c'" == "reg132" local vars x1 x3 x2 _cons
    if "`c'" == "regdup" local vars x1 x1d x2 _cons
    if "`c'" == "xtz" local vars x1 x2 z
    if "`c'" == "xt123" local vars x1 x2 x3
    foreach v of local vars {
        replace name = "`c'_b_`v'" in `i'
        replace value = `c'_b_`v' in `i'
        local ++i
        replace name = "`c'_se_`v'" in `i'
        replace value = `c'_se_`v' in `i'
        local ++i
    }
    replace name = "`c'_n" in `i'
    replace value = `c'_n in `i'
    local ++i
}
drop if name == ""
save "tests/stata/fixtures/expected/collinear.dta", replace
