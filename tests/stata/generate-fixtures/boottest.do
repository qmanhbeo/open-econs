*! Wild cluster restricted bootstrap parity fixture for verimetrics boottest()
*! Ground truth = Roodman et al. (2019) boottest (SSC: ssc install boottest).
*!
*! Same data and cases as tests/r/generate-fixtures/wildboot.R.  With 8 and
*! 12 clusters, reps(9999) exceeds 2^G, so boottest enumerates every
*! Rademacher sign vector: the p-values are exact and no seed matters.
*! ptolerance(1e-12) makes the confidence-interval search run to a tight
*! tolerance (its default stops near 1e-6).
*!
*! Records, per case: p-value (r(p)), t statistic (r(t)), number of
*! bootstrap draws (r(reps)), and the 95% interval bounds (r(CI)).

clear all
set more off
set type double

import delimited "tests/r/fixtures/inputs/wildboot_input.csv", clear

program define record
    args prefix
    scalar `prefix'_p = r(p)
    scalar `prefix'_t = r(t)
    scalar `prefix'_reps = r(reps)
    matrix CI = r(CI)
    scalar `prefix'_lo = CI[1,1]
    scalar `prefix'_hi = CI[1,2]
    scalar `prefix'_nci = rowsof(CI)
end

local opts reps(9999) weighttype(rademacher) ptolerance(1e-12) nograph

regress y x1 x2, vce(cluster g8)
boottest x1, `opts'
record ols_g8_x1
boottest x2, `opts'
record ols_g8_x2
boottest x1 = 0.5, `opts'
record ols_g8_x1_r

regress y x1 x2, vce(cluster g12)
boottest x1, `opts'
record ols_g12_x1

* fixed effect not nested in the clusters
areg y x1 x2, absorb(fe) vce(cluster g8)
boottest x1, `opts'
record fe_g8_x1

clear
set obs 40
gen str32 name = ""
gen double value = .
local i = 1
foreach c in ols_g8_x1 ols_g8_x2 ols_g8_x1_r ols_g12_x1 fe_g8_x1 {
    foreach s in p t reps lo hi nci {
        replace name = "`c'_`s'" in `i'
        replace value = `c'_`s' in `i'
        local ++i
    }
}
drop if name == ""
save "tests/stata/fixtures/expected/boottest.dta", replace
