# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>=2.1.0,<3"]
# ///
"""Replicate Table 3 of Autor, Dorn & Hanson (2013) with verimetrics.

"The China Syndrome: Local Labor Market Effects of Import Competition in the
United States", American Economic Review 103(6), 2121-2168.

Did places more exposed to Chinese imports lose more manufacturing jobs? US
imports are instrumented with Chinese exports to other rich countries.

Run:  uv run replicate.py
It downloads the data, runs the regressions, compares each number with the
printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import io
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

import verimetrics as vm

# The authors' commuting-zone data, as packaged in the R package ShiftShareSE.
DATA_URL = (
    "https://raw.githubusercontent.com/cran/ShiftShareSE/"
    "99203db548d7a02b081f4a12459733bb4bbef18d/tests/testthat/adh.dta"
)
DATA_SHA256 = "e8b877dc9d0d5af64e5250a396a1cc736771ba0021bcef5f7faffeaf4cb7816b"

IV_PANEL = "Table 3, panel I: 2SLS, change in manufacturing employment share"
FIRST_PANEL = "Table 3, panel II: first stage"
ROWS = {  # variable: row label
    "shock": "Imports from China per worker",
    "l_shind_manuf_cbp": "% employment in manufacturing",
    "l_sh_popedu_c": "% college-educated",
    "l_sh_popfborn": "% foreign-born",
    "l_sh_empl_f": "% employment among women",
    "l_sh_routine33": "% in routine occupations",
    "l_task_outsource": "Offshorability index",
}
CONTROLS = [  # columns 1-6
    "t2",
    "t2 + l_shind_manuf_cbp",
    "t2 + l_shind_manuf_cbp + C(division)",
    "t2 + l_shind_manuf_cbp + l_sh_popedu_c + l_sh_popfborn + l_sh_empl_f + C(division)",
    "t2 + l_shind_manuf_cbp + l_sh_routine33 + l_task_outsource + C(division)",
    "t2 + l_shind_manuf_cbp + l_sh_popedu_c + l_sh_popfborn + l_sh_empl_f"
    " + l_sh_routine33 + l_task_outsource + C(division)",
]
# Printed in the paper: (coefficient, standard error), columns 1-6.
PUBLISHED = {
    IV_PANEL: {
        ROWS["shock"]: [("-0.746", "0.068"), ("-0.610", "0.094"), ("-0.538", "0.091"),
                        ("-0.508", "0.081"), ("-0.562", "0.096"), ("-0.596", "0.099")],
        ROWS["l_shind_manuf_cbp"]: [(), ("-0.035", "0.022"), ("-0.052", "0.020"),
                                    ("-0.061", "0.017"), ("-0.056", "0.016"), ("-0.040", "0.013")],
        ROWS["l_sh_popedu_c"]: [(), (), (), ("-0.008", "0.016"), (), ("0.013", "0.012")],
        ROWS["l_sh_popfborn"]: [(), (), (), ("-0.007", "0.008"), (), ("0.030", "0.011")],
        ROWS["l_sh_empl_f"]: [(), (), (), ("-0.054", "0.025"), (), ("-0.006", "0.024")],
        ROWS["l_sh_routine33"]: [(), (), (), (), ("-0.230", "0.063"), ("-0.245", "0.064")],
        ROWS["l_task_outsource"]: [(), (), (), (), ("0.244", "0.252"), ("-0.059", "0.237")],
    },
    FIRST_PANEL: {
        "Chinese exports to other countries": [
            ("0.792", "0.079"), ("0.664", "0.086"), ("0.652", "0.090"),
            ("0.635", "0.090"), ("0.638", "0.087"), ("0.631", "0.087")],
        "R-squared": [("0.54",), ("0.57",), ("0.58",), ("0.58",), ("0.58",), ("0.58",)],
    },
}


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def estimate(df):
    """722 commuting zones, two periods; population weights, clustered by state."""
    options = {"data": df, "weights": "weights", "cluster": "statefip"}
    out, fits = {}, {"iv": [], "first": []}
    for col, controls in enumerate(CONTROLS, start=1):
        iv = vm.iv(f"d_sh_empl_mfg ~ {controls} | shock ~ IV", **options)
        for var, row in ROWS.items():
            if var in iv.coefficients:
                out[IV_PANEL, row, col] = (iv.coefficients[var], iv.std_errors[var])
        # The printed first-stage errors are robust, not clustered (see README).
        first = vm.ols(f"shock ~ IV + {controls}", data=df, weights="weights", vcov="HC1")
        out[FIRST_PANEL, "Chinese exports to other countries", col] = (
            first.coefficients["IV"], first.std_errors["IV"])
        out[FIRST_PANEL, "R-squared", col] = (first.r_squared,)
        fits["iv"].append(iv)
        fits["first"].append(first)
    assert iv.nobs == 1444
    return out, fits


def manuscript_tables(fits):
    """Table 3 as a reader would put it in a paper, built with vm.etable, in
    LaTeX, one file per panel."""
    results = Path(__file__).resolve().parent / "results"
    panels = (("panel_1", fits["iv"], list(ROWS), ("nobs", "vcov"),
               "Table 3, panel I: 2SLS, change in manufacturing employment share"),
              ("panel_2", fits["first"], ["IV"], ("nobs", "r2", "vcov"),
               "Table 3, panel II: first stage, imports from China per worker"))
    labels = {**ROWS, "IV": "Chinese exports to other countries"}
    for name, models, keep, stats, caption in panels:
        table = vm.etable(models, keep=keep, labels=labels, digits=3, stats=stats)
        (results / f"table3_{name}.tex").write_text(
            table.to_latex(caption=caption, label=f"tab:adh3_{name}") + "\n", encoding="utf-8")


def check(value, printed):
    """Compare at the precision the paper printed."""
    target = Decimal(printed.replace(",", ""))
    rounded = Decimal(repr(float(value))).quantize(
        Decimal(1).scaleb(target.as_tuple().exponent), rounding=ROUND_HALF_UP)
    return "match" if rounded == target else "DIFFERENT"


def write_results(published, estimates, notes):
    """published: {table: {row: [(coefficient, se) per column]}}, as printed."""
    rows, lines = [], []
    for table, body in published.items():
        width = max(len(cells) for cells in body.values())
        lines += [f"## {table}", "", "| |" + "".join(f" ({c}) |" for c in range(1, width + 1)),
                  "|---" * (width + 1) + "|"]
        for row, cells in body.items():
            shown = []
            for col, printed in enumerate(cells, start=1):
                if not printed:
                    shown.append("")
                    continue
                parts = []
                for stat, text in zip(("coefficient", "standard error"), printed):
                    value = estimates[table, row, col][stat == "standard error"]
                    status = check(value, text)
                    rows.append({"table": table, "row": row, "column": col, "statistic": stat,
                                 "published": text, "verimetrics": f"{value:.6f}", "status": status})
                    places = len(text.partition(".")[2])
                    ours = f"{value:,.{places}f}" + (" ✗" if status != "match" else "")
                    parts.append((ours, text))
                ours = parts[0][0] + (f" ({parts[1][0]})" if len(parts) > 1 else "")
                theirs = parts[0][1] + (f" ({parts[1][1]})" if len(parts) > 1 else "")
                shown.append(f"**{ours}**<br>{theirs}")
            lines.append(f"| {row} | " + " | ".join(shown) + " |")
        lines.append("")
    comparison = pd.DataFrame(rows)
    n_match = int((comparison["status"] == "match").sum())
    top = [f"{len(comparison)} published numbers checked: **{n_match} match** at the printed "
           f"precision, {len(comparison) - n_match} differ (marked ✗).", "",
           "Each cell is **verimetrics** above the published value, with standard errors in "
           "parentheses.", ""]
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    comparison.to_csv(results / "comparison.csv", index=False)
    (results / "tables.md").write_text("\n".join([*top, *lines, *notes]) + "\n", encoding="utf-8")
    print(top[0].replace("**", ""))
    print(f"Saved to {results}")


def main():
    df = pd.read_stata(io.BytesIO(download(DATA_URL, DATA_SHA256)))
    notes = ["Columns (3)-(6) include Census division dummies, and all columns a dummy for "
             "2000-2007. 1,444 observations. Weighted by start-of-period population share; "
             "standard errors clustered by state in panel I, robust in panel II (see the README)."]
    estimates, fits = estimate(df)
    write_results(PUBLISHED, estimates, notes)
    manuscript_tables(fits)


if __name__ == "__main__":
    main()
