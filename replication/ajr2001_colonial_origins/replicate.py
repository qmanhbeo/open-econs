# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>=2.0.2,<3"]
# ///
"""Replicate Table 4 of Acemoglu, Johnson & Robinson (2001) with verimetrics.

"The Colonial Origins of Comparative Development: An Empirical Investigation",
American Economic Review 91(5), 1369-1401.

Does better protection of property make countries richer? Institutions are
instrumented with the mortality rates European settlers faced centuries ago.

Run:  python replicate.py
It downloads the data, runs every regression in the table, compares each number
with the printed one, and writes results/table4.md and results/comparison.csv.
"""
import hashlib
import io
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

import verimetrics as vm

# The authors' maketable4.dta, from a pinned commit of QuantEcon's public copy.
DATA_URL = (
    "https://raw.githubusercontent.com/QuantEcon/lecture-python/"
    "6505ac096b16d496050a20fee7309ea4c54d6442"
    "/source/_static/lecture_specific/ols/maketable4.dta"
)
DATA_SHA256 = "2b34cce21b58a3a424a804e97a134106ab7010ef936bb68b3a244d3e271af404"

LABELS = {
    "avexpr": "Expropriation protection",
    "logem4": "Log settler mortality",
    "lat_abst": "Latitude",
    "asia": "Asia",
    "africa": "Africa",
    "other_cont": "Other continent",
    "r2": "R-squared",
    "n": "Observations",
}

# Numbers printed in the paper, columns 1-9 ("" = not in that column).
# Strings, so the printed precision is kept.
PUBLISHED = {
    ("2SLS", "avexpr", "coef"): ["0.94", "1.00", "1.28", "1.21", "0.58", "0.58", "0.98", "1.10", "0.98"],
    ("2SLS", "avexpr", "se"): ["0.16", "0.22", "0.36", "0.35", "0.10", "0.12", "0.30", "0.46", "0.17"],
    ("2SLS", "lat_abst", "coef"): ["", "-0.65", "", "0.94", "", "0.04", "", "-1.20", ""],
    ("2SLS", "lat_abst", "se"): ["", "1.34", "", "1.46", "", "0.84", "", "1.8", ""],
    ("2SLS", "asia", "coef"): [""] * 6 + ["-0.92", "-1.10", ""],
    ("2SLS", "asia", "se"): [""] * 6 + ["0.40", "0.52", ""],
    ("2SLS", "africa", "coef"): [""] * 6 + ["-0.46", "-0.44", ""],
    ("2SLS", "africa", "se"): [""] * 6 + ["0.36", "0.42", ""],
    ("2SLS", "other_cont", "coef"): [""] * 6 + ["-0.94", "-0.99", ""],
    ("2SLS", "other_cont", "se"): [""] * 6 + ["0.85", "1.0", ""],
    ("First stage", "logem4", "coef"): ["-0.61", "-0.51", "-0.39", "-0.39", "-1.20", "-1.10", "-0.43", "-0.34", "-0.63"],
    ("First stage", "logem4", "se"): ["0.13", "0.14", "0.13", "0.14", "0.22", "0.24", "0.17", "0.18", "0.13"],
    ("First stage", "lat_abst", "coef"): ["", "2.00", "", "-0.11", "", "0.99", "", "2.00", ""],
    ("First stage", "lat_abst", "se"): ["", "1.34", "", "1.50", "", "1.43", "", "1.40", ""],
    ("First stage", "asia", "coef"): [""] * 6 + ["0.33", "0.47", ""],
    ("First stage", "asia", "se"): [""] * 6 + ["0.49", "0.50", ""],
    ("First stage", "africa", "coef"): [""] * 6 + ["-0.27", "-0.26", ""],
    ("First stage", "africa", "se"): [""] * 6 + ["0.41", "0.41", ""],
    ("First stage", "other_cont", "coef"): [""] * 6 + ["1.24", "1.1", ""],
    ("First stage", "other_cont", "se"): [""] * 6 + ["0.84", "0.84", ""],
    ("First stage", "r2", "stat"): ["0.27", "0.30", "0.13", "0.13", "0.47", "0.47", "0.30", "0.33", "0.28"],
    ("OLS", "avexpr", "coef"): ["0.52", "0.47", "0.49", "0.47", "0.48", "0.47", "0.42", "0.40", "0.46"],
    ("OLS", "avexpr", "se"): ["0.06", "0.06", "0.08", "0.07", "0.07", "0.07", "0.06", "0.06", "0.06"],
    ("All", "n", "stat"): ["64", "64", "60", "60", "37", "37", "64", "64", "61"],
}


def load_data():
    with urlopen(DATA_URL, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise RuntimeError("The downloaded data is not the file this script expects.")
    df = pd.read_stata(io.BytesIO(raw))
    df = df[df["baseco"] == 1].copy()  # the paper's base sample: 64 ex-colonies
    df["other_cont"] = df["shortnam"].isin(["AUS", "MLT", "NZL"]).astype(int)
    return df


def estimate(df):
    """Run all 27 regressions; return {(panel, variable, kind, column): value}."""
    no_neo_europes = df[df["rich4"] != 1]
    no_africa = df[df["africa"] != 1]
    continents = "asia + africa + other_cont"
    columns = [  # outcome, controls, sample
        ("logpgp95", "1", df),
        ("logpgp95", "lat_abst", df),
        ("logpgp95", "1", no_neo_europes),
        ("logpgp95", "lat_abst", no_neo_europes),
        ("logpgp95", "1", no_africa),
        ("logpgp95", "lat_abst", no_africa),
        ("logpgp95", continents, df),
        ("logpgp95", f"lat_abst + {continents}", df),
        ("loghjypl", "1", df),  # log output per worker
    ]
    out = {}
    panels = {"2SLS": [], "First stage": [], "OLS": []}
    for col, (y, controls, sample) in enumerate(columns, start=1):
        sample = sample.dropna(subset=[y])
        # convention="r" divides by N-K, as the paper's standard errors do.
        # The default follows Stata's ivregress, which divides by N.
        fits = {
            "2SLS": vm.iv(f"{y} ~ {controls} | avexpr ~ logem4", data=sample,
                          vcov="iid", convention="r"),
            "First stage": vm.ols(f"avexpr ~ logem4 + {controls}", data=sample, vcov="iid"),
            "OLS": vm.ols(f"{y} ~ avexpr + {controls}", data=sample, vcov="iid"),
        }
        for panel, fit in fits.items():
            panels[panel].append(fit)
            for row in fit.tidy().itertuples():
                out[panel, row.term, "coef", col] = row.estimate
                out[panel, row.term, "se", col] = row.std_error
        out["First stage", "r2", "stat", col] = fits["First stage"].r_squared
        out["All", "n", "stat", col] = fits["2SLS"].nobs
    return out, panels


def manuscript_tables(panels, results):
    """Table 4 as a reader would put it in a paper: one LaTeX file per panel,
    built with vm.etable."""
    titles = {"2SLS": ("a", "Panel A: two-stage least squares, log GDP per capita"),
              "First stage": ("b", "Panel B: first stage, expropriation protection"),
              "OLS": ("c", "Panel C: ordinary least squares, log GDP per capita")}
    keep = {"2SLS": ["avexpr", "lat_abst"], "First stage": ["logem4", "lat_abst"],
            "OLS": ["avexpr"]}
    for panel, fits in panels.items():
        letter, title = titles[panel]
        table = vm.etable(fits, keep=keep[panel], labels=LABELS, digits=2,
                          stats=("nobs", "r2") if panel == "First stage" else ("nobs",))
        (results / f"table4_panel_{letter}.tex").write_text(
            table.to_latex(caption=f"Table 4, {title}", label=f"tab:ajr4{letter}") + "\n",
            encoding="utf-8")


def check(value, printed):
    """Compare at the precision the paper printed."""
    def rounded(x, places):
        return Decimal(x).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)

    target = Decimal(printed)
    if rounded(repr(float(value)), -target.as_tuple().exponent) == target:
        return "match"
    # Some printed values of 1 or more carry two significant digits padded with
    # a zero: -1.21 is printed as -1.20.
    if abs(target) >= 1 and rounded(str(rounded(repr(float(value)), 2)), 1) == target:
        return "coarser rounding in paper"
    return "DIFFERENT"


def compare(estimates):
    rows = []
    for (panel, var, kind), printed in PUBLISHED.items():
        for col, text in enumerate(printed, start=1):
            if text:
                value = estimates[panel, var, kind, col]
                rows.append({"panel": panel, "column": col, "variable": var, "statistic": kind,
                             "published": text, "verimetrics": f"{value:.6f}",
                             "status": check(value, text)})
    return pd.DataFrame(rows)


def to_markdown(estimates, comparison):
    n_match = (comparison["status"] == "match").sum()
    n_coarse = (comparison["status"] == "coarser rounding in paper").sum()
    n_diff = (comparison["status"] == "DIFFERENT").sum()
    lines = [
        "# Table 4: IV regressions of log GDP per capita", "",
        (f"{len(comparison)} published numbers checked: **{n_match} match** at the printed precision, "
         f"{n_coarse} match once the paper's coarser rounding is allowed for (marked †), "
         f"{n_diff} differ (marked ✗)."), "",
        "Each cell is **verimetrics** / published, with standard errors in parentheses.", "",
        "| | " + " | ".join(f"({c})" for c in range(1, 10)) + " |",
        "|---" * 10 + "|",
    ]
    status = comparison.set_index(["panel", "variable", "statistic", "column"])["status"]
    marks = {"match": "", "coarser rounding in paper": " †", "DIFFERENT": " ✗"}
    last_panel = None
    for (panel, var, kind), printed in PUBLISHED.items():
        if panel != last_panel:
            lines.append(f"| **{panel}** |" + " |" * 9)
            last_panel = panel
        cells = []
        for col, text in enumerate(printed, start=1):
            if not text:
                cells.append("")
                continue
            value = estimates[panel, var, kind, col]
            ours = f"{value:.0f}" if var == "n" else f"{value:.2f}"
            mark = marks[status[panel, var, kind, col]]
            cells.append(f"(**{ours}**) / ({text}){mark}" if kind == "se" else f"**{ours}** / {text}{mark}")
        lines.append(f"| {'' if kind == 'se' else LABELS[var]} | " + " | ".join(cells) + " |")
    lines += ["", ("Columns: (1)-(2) base sample; (3)-(4) without the US, Canada, Australia and "
              "New Zealand; (5)-(6) without Africa; (7)-(8) with continent dummies; "
              "(9) outcome is log output per worker.")]
    return "\n".join(lines) + "\n"


def main():
    estimates, panels = estimate(load_data())
    comparison = compare(estimates)
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    comparison.to_csv(results / "comparison.csv", index=False)
    report = to_markdown(estimates, comparison)
    (results / "table4.md").write_text(report, encoding="utf-8")
    manuscript_tables(panels, results)

    print(f"Effect of institutions on log GDP per capita, column 1: "
          f"{estimates['2SLS', 'avexpr', 'coef', 1]:.2f} "
          f"({estimates['2SLS', 'avexpr', 'se', 1]:.2f}); paper: 0.94 (0.16)")
    print(comparison["status"].value_counts().to_string())
    print(f"Saved to {results}")


if __name__ == "__main__":
    main()
