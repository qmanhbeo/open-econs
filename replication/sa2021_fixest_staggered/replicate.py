# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>2.2.0,<3", "pyreadr"]
# ///
"""Replicate the Sun & Abraham (2021) example in fixest's walkthrough.

Sun, L. and S. Abraham (2021), "Estimating Dynamic Treatment Effects in Event
Studies with Heterogeneous Treatment Effects", Journal of Econometrics 225(2).
The R package fixest implements it as sunab() and illustrates it, in its
walkthrough vignette, on base_stagg: a simulated panel of 95 units over 10
years with treatment starting in years 2 to 10, and never for 5 units
(cohort coded 10000), true effect -1 on average.

Run:  uv run replicate.py   (a few seconds)
It downloads the data (30 KB), fits the model, compares each number with the
printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import pyreadr

import verimetrics as vm

# base_stagg as packaged in the R package fixest (GPL-3), at the commit whose
# inst/doc/fixest_walkthrough.html holds the printed output below.
COMMIT = "166c3b7a4d376af8687e7afabc9c12a00c41fc1c"
DATA_URL = f"https://raw.githubusercontent.com/cran/fixest/{COMMIT}/data/base_stagg.RData"
DATA_SHA256 = "f29125dab85d511e8f129f6497135646b605868f40c930a870cb7d0f4c94048b"

# res_sa20 = feols(y ~ x1 + sunab(year_treated, year) | id + year, base_stagg)
# summary(res_sa20, agg = "att"), IID standard errors.
ATT_TABLE = "summary(res_sa20, agg = \"att\")"
ATT_PRINTED = {
    "x1": ("0.994678", "0.018823"),
    "ATT": ("-1.133749", "0.194764"),
}
FIT_PRINTED = {"Observations": "950", "Adj. R2": "0.887984"}
# head(etable(res_sa20, agg = FALSE), 20): (relative year, cohort) cells.
CELLS = "head(etable(res_sa20, agg = FALSE), 20)"
CELLS_PRINTED = {
    (-9, 10): ("0.3518", "0.6829"), (-8, 9): ("0.0339", "0.6826"),
    (-8, 10): ("-0.1919", "0.6818"), (-7, 8): ("-0.5894", "0.6818"),
    (-7, 9): ("0.8730", "0.6836"), (-7, 10): ("0.0195", "0.6822"),
    (-6, 7): ("-0.0421", "0.6819"), (-6, 8): ("-0.6576", "0.6820"),
    (-6, 9): ("0.8777", "0.6826"), (-6, 10): ("-0.4036", "0.6819"),
    (-5, 6): ("-0.6580", "0.6821"), (-5, 7): ("-0.3170", "0.6832"),
    (-5, 8): ("-0.2382", "0.6820"), (-5, 9): ("0.3015", "0.6841"),
    (-5, 10): ("-0.5648", "0.6818"), (-4, 5): ("-0.9835", "0.6819"),
    (-4, 6): ("0.3604", "0.6824"),
}
# Not reproduced: the RMSE and within R-squared of the summary (did_sa()
# does not report them), the naive two-way fixed effects event study and the
# plot.


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_data():
    raw = download(DATA_URL, DATA_SHA256)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "base_stagg.RData"
        path.write_bytes(raw)
        return pyreadr.read_r(str(path))["base_stagg"]


def check(value, printed):
    """Compare at the precision the vignette printed."""
    target = Decimal(printed)
    rounded = Decimal(repr(float(value))).quantize(
        Decimal(1).scaleb(target.as_tuple().exponent), rounding=ROUND_HALF_UP)
    return "match" if rounded == target else "DIFFERENT"


def main():
    df = load_data()
    fit = vm.did_sa(df, outcome="y", cohort="year_treated", period="year",
                    entity="id", time="year", covariates=["x1"])
    rows, lines = [], []

    def record(table, row, stat, printed, value):
        status = check(value, printed)
        rows.append({"table": table, "row": row, "statistic": stat, "published": printed,
                     "verimetrics": f"{value:.6f}", "status": status})
        places = len(printed.partition(".")[2])
        return f"**{value:.{places}f}**" + ("" if status == "match" else " ✗") + f"<br>{printed}"

    values = {"x1": (fit.coefficients["x1"], fit.std_errors["x1"]),
              "ATT": (fit.att, fit.att_se)}
    lines += [f"## {ATT_TABLE}", "", "| | Estimate | Std. Error |", "|---|---|---|"]
    for name, (p_est, p_se) in ATT_PRINTED.items():
        est, se = values[name]
        lines.append(f"| {name} | {record(ATT_TABLE, name, 'estimate', p_est, est)} | "
                     f"{record(ATT_TABLE, name, 'standard error', p_se, se)} |")
    fit_values = {"Observations": len(df), "Adj. R2": fit.adj_r_squared}
    for name, printed in FIT_PRINTED.items():
        lines.append(f"| {name} | {record(ATT_TABLE, name, 'value', printed, fit_values[name])}"
                     " | |")

    lines += ["", f"## {CELLS}", "", "| Cell | Estimate | Std. Error |", "|---|---|---|"]
    for (rel, cohort), (p_est, p_se) in CELLS_PRINTED.items():
        term = f"time::{rel}:cohort::{cohort}"
        name = f"year = {rel} x cohort = {cohort}"
        lines.append(f"| {name} | "
                     f"{record(CELLS, name, 'estimate', p_est, fit.coefficients[term])} | "
                     f"{record(CELLS, name, 'standard error', p_se, fit.std_errors[term])} |")
    lines.append("")

    comparison = pd.DataFrame(rows)
    n_match = int((comparison["status"] == "match").sum())
    top = [f"{len(comparison)} published numbers checked: **{n_match} match** at the printed "
           f"precision, {len(comparison) - n_match} differ (marked ✗).", "",
           "Each cell is **verimetrics** above the published value.", ""]
    notes = ["IID standard errors, as printed in the walkthrough. Observations are the "
             "rows of the data: every row is in the estimation sample here.", "",
             "Not reproduced: the RMSE and within R-squared, which `did_sa()` does not "
             "report, and the naive two-way fixed effects event study."]
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    comparison.to_csv(results / "comparison.csv", index=False)
    (results / "tables.md").write_text("\n".join([*top, *lines, *notes]) + "\n", encoding="utf-8")
    manuscript_table(fit, results)
    print(top[0].replace("**", ""))
    print(f"Saved to {results}")


def manuscript_table(fit, results):
    """The cohort-by-period estimates as a reader would put them in a paper,
    built with vm.etable, in LaTeX. The ATT is an aggregate, not a
    coefficient, so etable has no row for it."""
    table = vm.etable({"Sun-Abraham": fit}, digits=4, stats=("vcov",))
    (results / "sunab.tex").write_text(
        table.to_latex(caption="Sun-Abraham estimates on fixest's base_stagg",
                       label="tab:sunab") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
