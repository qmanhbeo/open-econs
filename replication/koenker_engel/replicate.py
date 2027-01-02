# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>=2.2.0,<3", "pyreadr"]
# ///
"""Replicate the Engel-curve quantile regressions in Koenker's quantreg vignette.

Koenker, R., "Quantile Regression in R: A Vignette", shipped with the R package
quantreg. The data are Engel's (1857) 235 Belgian working-class households:
annual household income and food expenditure, in Belgian francs.

Run:  uv run replicate.py   (a few seconds)
It downloads the data (4 KB), fits the quantile regressions, compares each
number with the printed one, and writes results/tables.md and
results/comparison.csv.
"""
import hashlib
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import pyreadr

import verimetrics as vm

# engel as packaged in the R package quantreg (GPL-2/3), at the commit whose
# inst/doc/rq.pdf holds the printed output below (quantreg 6.1).
COMMIT = "43abb16645d5e78d1377896ebd19d760efd2ace9"
DATA_URL = f"https://raw.githubusercontent.com/cran/quantreg/{COMMIT}/data/engel.rda"
DATA_SHA256 = "098c8d7cb3a0bca51a86215a03036a0c5df854e8661bea074b625777056ca550"

# Section 3: fit1 <- rq(foodexp ~ income, tau = .5, data = engel); print(fit1)
MEDIAN = "Section 3: rq(foodexp ~ income, tau = 0.5)"
MEDIAN_PRINTED = {"(Intercept)": "81.4822474", "income": "0.5601806"}
# Table 1, Engel's Law: rq(foodexp ~ xx, tau = c(.05, .25, .5, .75, .95)),
# xx = income centred at its mean.
TABLE_1 = "Table 1: Engel's Law, income centred at its mean"
TABLE_1_PRINTED = {
    0.05: ("462.223", "0.343"),
    0.25: ("561.277", "0.474"),
    0.50: ("631.845", "0.560"),
    0.75: ("695.123", "0.644"),
    0.95: ("760.745", "0.709"),
}
# Not reproduced: the rank-inversion confidence intervals (Table 1 and
# summary(fit1)), the Hall-Sheather "nid" standard errors of summary(fit1,
# se = "nid"), and the anova() test of equal slopes across quantiles;
# vm.quantile_reg() offers none of these.


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_data():
    raw = download(DATA_URL, DATA_SHA256)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "engel.rda"
        path.write_bytes(raw)
        return pyreadr.read_r(str(path))["engel"]


def check(value, printed):
    """Compare at the precision the vignette printed."""
    target = Decimal(printed)
    rounded = Decimal(repr(float(value))).quantize(
        Decimal(1).scaleb(target.as_tuple().exponent), rounding=ROUND_HALF_UP)
    return "match" if rounded == target else "DIFFERENT"


def main():
    df = load_data()
    df["xx"] = df["income"] - df["income"].mean()
    rows, lines = [], []

    def record(table, row, stat, printed, value):
        status = check(value, printed)
        rows.append({"table": table, "row": row, "statistic": stat, "published": printed,
                     "verimetrics": f"{value:.7f}", "status": status})
        places = len(printed.partition(".")[2])
        return f"**{value:.{places}f}**" + ("" if status == "match" else " ✗") + f"<br>{printed}"

    median = vm.quantile_reg("foodexp ~ income", df, tau=0.5)
    lines += [f"## {MEDIAN}", "", "| | Coefficient |", "|---|---|"]
    for name, printed in MEDIAN_PRINTED.items():
        value = median.coefficients["Intercept" if name == "(Intercept)" else name]
        lines.append(f"| {name} | {record(MEDIAN, name, 'estimate', printed, value)} |")

    lines += ["", f"## {TABLE_1}", "", "| Quantile | (Intercept) | xx |", "|---|---|---|"]
    table_1_fits = {}
    for tau, (p_int, p_slope) in TABLE_1_PRINTED.items():
        fit = vm.quantile_reg("foodexp ~ xx", df, tau=tau)
        table_1_fits[f"{tau:.2f}"] = fit
        cells = [record(TABLE_1, f"tau = {tau:.2f}", "(Intercept)", p_int,
                        fit.coefficients["Intercept"]),
                 record(TABLE_1, f"tau = {tau:.2f}", "xx", p_slope, fit.coefficients["xx"])]
        lines.append(f"| {tau:.2f} | " + " | ".join(cells) + " |")
    lines.append("")

    comparison = pd.DataFrame(rows)
    n_match = int((comparison["status"] == "match").sum())
    top = [f"{len(comparison)} published numbers checked: **{n_match} match** at the printed "
           f"precision, {len(comparison) - n_match} differ (marked ✗).", "",
           "Each cell is **verimetrics** above the published value.", ""]
    notes = ["Not reproduced: the rank-inversion confidence intervals, the Hall-Sheather "
             "(\"nid\") standard errors and the test of equal slopes across quantiles, "
             "which `vm.quantile_reg()` does not offer."]
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    comparison.to_csv(results / "comparison.csv", index=False)
    (results / "tables.md").write_text("\n".join([*top, *lines, *notes]) + "\n", encoding="utf-8")
    manuscript_table(table_1_fits, results)
    print(top[0].replace("**", ""))
    print(f"Saved to {results}")


def manuscript_table(fits, results):
    """Table 1 as a reader would put it in a paper, built with vm.etable, in
    LaTeX, one column per quantile. It shows standard errors (Stata's default
    i.i.d. sparsity estimate) where the vignette prints rank-inversion
    confidence intervals, which verimetrics does not compute."""
    table = vm.etable(fits, digits=3, stats=("nobs",),
                      labels={"Intercept": "(Intercept)", "xx": "Income (centred)"})
    (results / "table1.tex").write_text(
        table.to_latex(caption="Table 1, Engel's law: quantile regressions of food "
                               "expenditure on income", label="tab:engel1") + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
