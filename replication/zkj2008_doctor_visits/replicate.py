# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>2.2.0,<3", "pyreadr"]
# ///
"""Replicate the Poisson and negative binomial fits of Zeileis, Kleiber & Jackman (2008).

"Regression Models for Count Data in R", Journal of Statistical Software 27(8).
The data are Deb and Trivedi's (1997) NMES 1988 sample of 4,406 Americans aged
66 and over: how many times did each visit a physician's office?

Run:  uv run replicate.py   (a few seconds)
It downloads the data (60 KB), runs the regressions, compares each number with
the printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import tempfile
import warnings
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import pyreadr

import verimetrics as vm

# NMES 1988, as packaged in the R package AER (GPL-2/3).
DATA_URL = (
    "https://raw.githubusercontent.com/cran/AER/"
    "342a1842306047a279e47026c3800718221a3b2c/data/NMES1988.rda"
)
DATA_SHA256 = "2dae304cb1c14fdac951f0ee4f9f7102e09b4ae287fd1a91d929caf213764ee8"

TERMS = ["(Intercept)", "hosp", "healthpoor", "healthexcellent", "numchron",
         "gendermale", "school", "privinsyes"]
FORMULA = "ofp ~ " + " + ".join(TERMS[1:])

# The `summary(fm_pois)` output printed in Section 3.2: (estimate, standard error).
POISSON = "Section 3.2: Poisson regression, summary(fm_pois)"
POISSON_PRINTED = {
    "(Intercept)": ("1.028874", "0.023785"),
    "hosp": ("0.164797", "0.005997"),
    "healthpoor": ("0.248307", "0.017845"),
    "healthexcellent": ("-0.361993", "0.030304"),
    "numchron": ("0.146639", "0.004580"),
    "gendermale": ("-0.112320", "0.012945"),
    "school": ("0.026143", "0.001843"),
    "privinsyes": ("0.201687", "0.016860"),
}

# Table 2: (estimate, standard error) for the ML Poisson, the sandwich-adjusted
# Poisson and the negative binomial (glm.nb) columns, then log-likelihoods.
TABLE_2 = "Table 2: count regression models for the NMES data"
TABLE_2_PRINTED = {
    "(Intercept)": [("1.029", "0.024"), ("1.029", "0.065"), ("0.929", "0.055")],
    "hosp": [("0.165", "0.006"), ("0.165", "0.022"), ("0.218", "0.020")],
    "healthpoor": [("0.248", "0.018"), ("0.248", "0.054"), ("0.305", "0.049")],
    "healthexcellent": [("-0.362", "0.030"), ("-0.362", "0.077"), ("-0.342", "0.061")],
    "numchron": [("0.147", "0.005"), ("0.147", "0.013"), ("0.175", "0.012")],
    "gendermale": [("-0.112", "0.013"), ("-0.112", "0.035"), ("-0.126", "0.031")],
    "school": [("0.026", "0.002"), ("0.026", "0.005"), ("0.027", "0.004")],
    "privinsyes": [("0.202", "0.017"), ("0.202", "0.043"), ("0.224", "0.039")],
    "log L": [("-17971.6",), (), ("-12170.6",)],
}
# Not reproduced: the quasi-Poisson, hurdle and zero-inflated columns
# (verimetrics has none of these models).


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_data():
    raw = download(DATA_URL, DATA_SHA256)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "NMES1988.rda"
        path.write_bytes(raw)
        d = pyreadr.read_r(str(path))["NMES1988"]
    # The paper's names (DebTrivedi.rda) and its dummy coding.
    return pd.DataFrame({
        "ofp": d["visits"], "hosp": d["hospital"],
        "healthpoor": (d["health"] == "poor").astype(int),
        "healthexcellent": (d["health"] == "excellent").astype(int),
        "numchron": d["chronic"], "gendermale": (d["gender"] == "male").astype(int),
        "school": d["school"], "privinsyes": (d["insurance"] == "yes").astype(int),
        "everyone": 1,
    })


def fits(df):
    """The paper's models, as verimetrics fits them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", vm.errors.ConventionWarning)
        # vm.poisson() needs a fixed effect; one for the whole sample is the
        # intercept (which it then does not report).
        pois = vm.poisson(FORMULA, df, fixed_effects=["everyone"], vcov="iid")
        # Robust errors. R's sandwich() is HC0; verimetrics offers HC1, which is
        # N/(N-K) = 1.0016 times larger in variance (see README).
        pois_hc = vm.poisson(FORMULA, df, fixed_effects=["everyone"], vcov="HC1",
                             convention="r")
        nb = vm.nbreg(FORMULA, df, dispersion="const", vcov="iid", convention="r")
    return pois, pois_hc, nb


def term(name):
    return "Intercept" if name == "(Intercept)" else name


def cell(fit, name):
    if term(name) not in fit.coefficients.index:
        return None
    return (fit.coefficients[term(name)], fit.std_errors[term(name)])


def check(value, printed):
    """Compare at the precision the paper printed."""
    target = Decimal(printed.replace(",", ""))
    rounded = Decimal(repr(float(value))).quantize(
        Decimal(1).scaleb(target.as_tuple().exponent), rounding=ROUND_HALF_UP)
    return "match" if rounded == target else "DIFFERENT"


def write_results(published, estimates, notes):
    """published: {table: {row: [printed cells per column]}}; a cell is a tuple of
    strings (estimate, standard error) or empty."""
    rows, lines = [], []
    for table, body in published.items():
        width = max(len(cells) for cells in body.values())
        headers = body.pop("_headers", None) or [f"({c})" for c in range(1, width + 1)]
        lines += [f"## {table}", "", "| |" + "".join(f" {h} |" for h in headers),
                  "|---" * (width + 1) + "|"]
        for row, cells in body.items():
            shown = []
            for col, printed in enumerate(cells, start=1):
                if not printed:
                    shown.append("")
                    continue
                parts = []
                for stat, text in zip(("estimate", "standard error"), printed):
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
    df = load_data()
    pois, pois_hc, nb = fits(df)
    published = {POISSON: {"_headers": ["Estimate (s.e.)"]},
                 TABLE_2: {"_headers": ["Poisson, ML", "Poisson, sandwich",
                                        "Negative binomial"]}}
    estimates = {}
    for name, printed in POISSON_PRINTED.items():
        got = cell(pois, name)
        if got is None:
            continue
        published[POISSON][name] = [printed]
        estimates[POISSON, name, 1] = got
    for name, cells in TABLE_2_PRINTED.items():
        row = []
        for col, (fit, printed) in enumerate(zip((pois, pois_hc, nb), cells), start=1):
            got = (fit.llf,) if name == "log L" else cell(fit, name)
            if got is None or not printed:
                row.append(())
                continue
            row.append(printed)
            estimates[TABLE_2, name, col] = got
        if any(row):
            published[TABLE_2][name] = row
    notes = [
        "Poisson: maximum likelihood with model-based errors; the sandwich column uses "
        "HC1 errors where the paper uses HC0 (R `sandwich()`), see README. The Poisson "
        "intercept is not shown because `vm.poisson()` needs a fixed effect and "
        "absorbs the intercept in it. Negative binomial: NB2 (`dispersion=\"const\"`), "
        "errors from the GLM information with theta fixed, as `summary(glm.nb())`.",
    ]
    write_results(published, estimates, notes)
    manuscript_table_2(pois, pois_hc, nb)


def manuscript_table_2(pois, pois_hc, nb):
    """Table 2 (its Poisson and negative binomial columns) as a reader would put
    it in a paper, built with vm.etable, in LaTeX. The Poisson intercept is
    absorbed in a fixed effect (see fits()), so its row is empty there."""
    labels = {"Intercept": "(Intercept)"}
    table = vm.etable({"Poisson": pois, "Poisson, robust": pois_hc, "Neg. binomial": nb},
                      keep=[term(t) for t in TERMS], labels=labels, digits=3,
                      stats=("nobs", "ll", "vcov"))
    results = Path(__file__).resolve().parent / "results"
    (results / "table2.tex").write_text(
        table.to_latex(caption="Table 2, count regression models for the NMES data",
                       label="tab:zkj2") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
