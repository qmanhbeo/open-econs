# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>=2.2.0,<3", "scipy"]
# ///
"""Replicate Table 2 of Acemoglu, Naidu, Restrepo & Robinson (2019) with verimetrics.

"Democracy Does Cause Growth", Journal of Political Economy 127(1), 47-100.

Does GDP per capita grow faster after a country becomes a democracy? The model
regresses log GDP on democracy, 1 to 8 of its own lags, and country and year
effects, over 175 countries and 1960-2010.

Run:  uv run replicate.py   (about a minute)
It downloads the data (24 MB), runs the regressions, compares each number with
the printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import io
import warnings
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.stats import chi2
from scipy.stats import f as f_dist

import verimetrics as vm

# The authors' panel, as packaged in xmarquez/democracyData (GPL-3).
DATA_URL = (
    "https://raw.githubusercontent.com/xmarquez/democracyData/"
    "345ee463470a547cd86f1ae57f621e66257073b1/data-raw/DDCGdata_final.dta"
)
DATA_SHA256 = "097899861dc11e11256105dee814883e57b818b1e6627c16dd8676c36192bbe8"

LAGS = (1, 2, 4, 8)  # lags of GDP in columns 1-4, and again in columns 5-8

# Printed in the paper: (estimate, standard error).
TABLE_2 = "Table 2: effect of democracy on (log) GDP per capita"
PUBLISHED = {
    TABLE_2: {
        "Democracy": [
            ("0.973", "0.294"), ("0.651", "0.248"), ("0.787", "0.226"), ("0.887", "0.245"),
            ("0.959", "0.477"), ("0.797", "0.417"), ("0.875", "0.374"), ("0.659", "0.378")],
        "Log GDP, first lag": [
            ("0.973", "0.006"), ("1.266", "0.038"), ("1.238", "0.038"), ("1.233", "0.039"),
            ("0.946", "0.009"), ("1.216", "0.041"), ("1.204", "0.041"), ("1.204", "0.038")],
        "Log GDP, second lag": [
            (), ("-0.300", "0.037"), ("-0.207", "0.046"), ("-0.214", "0.043"),
            (), ("-0.270", "0.038"), ("-0.193", "0.045"), ("-0.205", "0.042")],
        "Log GDP, third lag": [
            (), (), ("-0.026", "0.028"), ("-0.021", "0.028"),
            (), (), ("-0.028", "0.028"), ("-0.020", "0.027")],
        "Log GDP, fourth lag": [
            (), (), ("-0.043", "0.017"), ("-0.039", "0.034"),
            (), (), ("-0.036", "0.020"), ("-0.038", "0.033")],
        "P-value, lags 5 to 8": [(), (), (), ("0.565",), (), (), (), ("0.478",)],
        "Long-run effect of democracy": [
            ("35.587", "13.998"), ("19.599", "8.595"), ("21.240", "7.215"), ("22.008", "7.740"),
            ("17.608", "10.609"), ("14.882", "9.152"), ("16.448", "8.436"), ("11.810", "7.829")],
        "Effect after 25 years": [
            ("17.791", "5.649"), ("13.800", "5.550"), ("16.895", "5.297"), ("17.715", "5.455"),
            ("13.263", "7.281"), ("12.721", "7.371"), ("14.713", "7.128"), ("10.500", "6.653")],
        "Persistence of GDP": [
            ("0.973", "0.006"), ("0.967", "0.005"), ("0.963", "0.005"), ("0.960", "0.007"),
            ("0.946", "0.009"), ("0.946", "0.009"), ("0.947", "0.009"), ("0.944", "0.009")],
        "AR(2) test, p-value": [(), (), (), (), ("0.01",), ("0.08",), ("0.51",), ("0.95",)],
        "Observations": [("6,790",), ("6,642",), ("6,336",), ("5,688",),
                         ("6,615",), ("6,467",), ("6,161",), ("5,513",)],
        "Countries": [("175",)] * 8,
    },
}


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_data():
    raw = download(DATA_URL, DATA_SHA256)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnicodeWarning)  # accents in country names
        df = pd.read_stata(io.BytesIO(raw), convert_categoricals=False,
                           columns=["wbcode2", "year", "y", "dem"])
    df = df.astype({"year": int}).sort_values(["wbcode2", "year"], ignore_index=True)
    # Every country has a row for every year, so a shift is a one-year lag.
    assert (df.groupby("wbcode2")["year"].diff().dropna() == 1).all()
    for k in range(1, max(LAGS) + 1):
        df[f"L{k}"] = df.groupby("wbcode2")["y"].shift(k)
    return df


def within(df, p):
    """Country and year effects, errors clustered by country."""
    lags = [f"L{k}" for k in range(1, p + 1)]
    sample = df.dropna(subset=["y", "dem", *lags])
    fit = vm.fe(f"y ~ dem + {' + '.join(lags)}", data=sample,
                entity="wbcode2", time="year", cluster="wbcode2")
    return fit, lags, sample["wbcode2"].nunique()


def arellano_bond(df, p):
    """One-step difference GMM: y from t-2 back and democracy from t-1 back."""
    with warnings.catch_warnings():
        # Differencing makes some year dummies redundant, and with 2,500
        # instruments for 175 countries the Hansen test is not usable.
        warnings.simplefilter("ignore", vm.errors.CollinearityWarning)
        warnings.simplefilter("ignore", vm.errors.NumericalWarning)
        fit = vm.abond("y ~ dem + C(year)", data=df, entity="wbcode2", time="year", lags=p,
                       step="one-step", exogenous=["C(year)"], collapse=False, small=False,
                       gmm_lags={"y": (2, None), "dem": (1, None)})
    return fit, [f"L{k}.y" for k in range(1, p + 1)]


def after_years(b, years):
    """Effect on GDP of a permanent move to democracy; b = (democracy, lags of y)."""
    path = []
    for _ in range(years):
        recent = path[::-1][:len(b) - 1]
        path.append(b[0] + sum(g * e for g, e in zip(b[1:], recent)))
    return path[-1]


def delta_method(function, b, V):
    """Value and standard error of a function of the coefficients."""
    step = 1e-6
    gradient = np.array([
        (function(b + step * unit) - function(b - step * unit)) / (2 * step)
        for unit in np.eye(len(b))])
    return function(b), float(np.sqrt(gradient @ V @ gradient))


def column(fit, lags, p_value):
    names = ["dem", *lags]
    b = fit.coefficients[names].to_numpy()
    V = fit.vcov().loc[names, names].to_numpy()
    out = {"Democracy": (b[0], fit.std_errors["dem"])}
    for word, name in zip(("first", "second", "third", "fourth"), lags):
        out[f"Log GDP, {word} lag"] = (fit.coefficients[name], fit.std_errors[name])
    out["Long-run effect of democracy"] = delta_method(lambda c: c[0] / (1 - c[1:].sum()), b, V)
    out["Effect after 25 years"] = delta_method(lambda c: after_years(c, 25), b, V)
    out["Persistence of GDP"] = delta_method(lambda c: c[1:].sum(), b, V)
    if len(lags) == 8:
        wald = float(b[5:] @ np.linalg.solve(V[5:, 5:], b[5:]))
        out["P-value, lags 5 to 8"] = (p_value(wald),)
    out["Observations"] = (getattr(fit, "n_obs", None) or fit.nobs,)
    return out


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


def manuscript_tables(within_fits, gmm_fits):
    """Table 2 as a reader would put it in a paper, built with vm.etable, in
    LaTeX: the within columns and the GMM columns in one file each (their lag
    terms have different names, so etable cannot share rows between them).
    etable shows coefficients and standard statistics only, so the long-run
    effects and tests of the printed table are not in these files."""
    words = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
    labels = {"dem": "Democracy",
              **{f"L{k}": f"Log GDP, {w} lag" for k, w in enumerate(words, start=1)},
              **{f"L{k}.y": f"Log GDP, {w} lag" for k, w in enumerate(words, start=1)}}
    results = Path(__file__).resolve().parent / "results"
    for name, fits, lag_term, title in (
            ("within", within_fits, "L{k}", "within estimates, columns (1)-(4)"),
            ("gmm", gmm_fits, "L{k}.y", "Arellano-Bond GMM, columns (5)-(8)")):
        keep = ["dem", *[lag_term.format(k=k) for k in range(1, 5)]]
        table = vm.etable(fits, names=[f"({c})" for c in (range(1, 5) if name == "within"
                                                           else range(5, 9))],
                          keep=keep, labels=labels, digits=3, stats=("nobs", "vcov"))
        (results / f"table2_{name}.tex").write_text(
            table.to_latex(caption=f"Table 2, effect of democracy on GDP per capita: {title}",
                           label=f"tab:anrr2_{name}") + "\n", encoding="utf-8")


def main():
    df = load_data()
    estimates = {}
    within_fits, gmm_fits = [], []
    for i, p in enumerate(LAGS, start=1):
        fit, lags, countries = within(df, p)
        within_fits.append(fit)
        # Joint tests as Stata's test does them: F after the within estimator ...
        cells = {**column(fit, lags, lambda w: f_dist.sf(w / 4, 4, countries - 1)),
                 "Countries": (countries,)}
        estimates.update({(TABLE_2, row, i): cell for row, cell in cells.items()})

        fit, lags = arellano_bond(df, p)
        gmm_fits.append(fit)
        # ... and chi-squared after GMM.
        cells = {**column(fit, lags, lambda w: chi2.sf(w, 4)), "Countries": (fit.n_entities,),
                 "AR(2) test, p-value": (fit.ar2_pvalue,)}
        estimates.update({(TABLE_2, row, i + 4): cell for row, cell in cells.items()})
    notes = [
        "Columns (1)-(4) are within (fixed effects) estimates, columns (5)-(8) Arellano-Bond "
        "GMM estimates, each with 1, 2, 4 and 8 lags of GDP. GDP is 100 times its logarithm, "
        "so effects read as percent. Year effects in every column; standard errors allow for "
        "correlation within countries. Standard errors of the long-run effect, the effect "
        "after 25 years and persistence use the delta method."]
    write_results(PUBLISHED, estimates, notes)
    manuscript_tables(within_fits, gmm_fits)


if __name__ == "__main__":
    main()
