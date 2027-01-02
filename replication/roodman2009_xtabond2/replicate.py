# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>=2.3.0,<3", "pyreadr"]
# ///
"""Replicate Roodman (2009) on the data of Arellano & Bond (1991), with verimetrics.

"How to do xtabond2: An introduction to difference and system GMM in Stata",
Stata Journal 9(1), 86-136.

The article teaches dynamic panel estimation on employment in 140 British firms,
1976-1984, and prints Stata's output for seven estimators of the same equation, from
least squares to system GMM. It is the reference for anyone running xtabond2.

Run:  uv run replicate.py
It downloads the data, runs the regressions, compares each number with the
printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import warnings
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyreadr

import verimetrics as vm

# Arellano and Bond's panel (Stata's abdata.dta), as packaged in the R package
# panelvar (GPL-2 or later).
DATA_URL = "https://raw.githubusercontent.com/cran/panelvar/5e7b205f8ceb5d49b6dcaed902d1d6170f310f71/data/abdata.rda"
DATA_SHA256 = "4e11673a06fa18adda6957bfec4ca4898c11f3437f08228365125a31b55ae724"

# Printed in the article: (coefficient, standard error).
LEVELS = "Levels: (1) OLS, (2) firm dummies"
DIFF = "Differences: (1) Anderson-Hsiao 2SLS, (2) and (3) difference GMM"
SYSTEM = "System GMM"
PUBLISHED = {
    LEVELS: {
        "n, lag 1": [("1.044643", ".0336647"), (".7329476", ".039304")],
        "n, lag 2": [("-.0765426", ".0328437"), ("-.1394773", ".040026")],
        "w": [("-.5236727", ".0487799"), ("-.5597445", ".057033")],
        "w, lag 1": [(".4767538", ".0486954"), (".3149987", ".0609756")],
        "k": [(".3433951", ".0255185"), (".3884188", ".0309544")],
        "k, lag 1": [("-.2018991", ".0400683"), ("-.0805185", ".0384648")],
        "k, lag 2": [("-.1156467", ".0284922"), ("-.0278013", ".0328257")],
        "ys": [(".4328752", ".1226806"), (".468666", ".1231278")],
        "ys, lag 1": [("-.7679125", ".1658165"), ("-.6285587", ".15796")],
        "ys, lag 2": [(".3124721", ".111457"), (".0579764", ".1345353")],
        "R-squared": [("0.9944",), ("0.9961",)],
        "Observations": [("751",), ("751",)],
    },
    DIFF: {
        "n, lag 1": [("2.307626", "1.973193"), (".6862261", ".1445943"), (".8179867", ".0859761")],
        "n, lag 2": [("-.2240271", ".179043"), ("-.0853582", ".0560155"), ("-.1122756", ".0502366")],
        "w": [("-.8103626", ".261805"), ("-.6078208", ".1782055"), ("-.6816685", ".1425813")],
        "w, lag 1": [("1.422246", "1.179492"), (".3926237", ".1679931"), (".6557083", ".202368")],
        "k": [(".2530975", ".1447404"), (".3568456", ".0590203"), (".3525689", ".1217997")],
        "k, lag 1": [(), ("-.0580012", ".0731797"), ("-.1536626", ".0862928")],
        "k, lag 2": [(), ("-.0199475", ".0327126"), ("-.0304529", ".0321355")],
        "ys": [(".9905803", ".4630105"), (".6085073", ".1725313"), (".6509498", ".189582")],
        "ys, lag 1": [(), ("-.7111651", ".2317163"), ("-.9162028", ".2639274")],
        "ys, lag 2": [(), (".1057969", ".1412021"), (".2786584", ".1855286")],
        "AR(1) test, z": [(), ("-3.60",), ("-5.39",)],
        "AR(2) test, z": [(), ("-0.52",), ("-0.78",)],
        "Hansen test": [(), ("31.38",), ("73.72",)],
        "Hansen test, p-value": [(), ("0.177",), ("0.487",)],
        "Sargan test": [(), ("67.59",), ("120.62",)],
        "Instruments": [(), ("41",), ("90",)],
        "Observations": [("611",), ("611",), ("611",)],
        "Firms": [(), ("140",), ("140",)],
    },
    SYSTEM: {
        "n, lag 1": [(".9356053", ".026569")],
        "w": [("-.6309761", ".1192834")],
        "w, lag 1": [(".4826203", ".1383132")],
        "k": [(".4839299", ".0544281")],
        "k, lag 1": [("-.4243928", ".059088")],
        "1977": [("-.0240573", ".0296969")],
        "1978": [("-.0176523", ".0229277")],
        "1979": [("-.0026515", ".0207492")],
        "1980": [("-.0173995", ".0221715")],
        "1981": [("-.0435283", ".0193348")],
        "1982": [("-.0096193", ".0186829")],
        "1983": [(".0038132", ".0171959")],
        "Constant": [(".5522011", ".1971607")],
        "AR(1) test, z": [("-5.46",)],
        "AR(2) test, z": [("-0.25",)],
        "Hansen test": [("110.70",)],
        "Hansen test, p-value": [("0.218",)],
        "Sargan test": [("186.90",)],
        "Instruments": [("113",)],
        "Observations": [("891",)],
        "Firms": [("140",)],
    },
}
X = ["w", "wL1", "k", "kL1", "kL2", "ys", "ysL1", "ysL2"]


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def read_rda(raw, name):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "data.rda"
        path.write_bytes(raw)
        return pyreadr.read_r(str(path))[name]


def load_data():
    df = read_rda(download(DATA_URL, DATA_SHA256), "abdata")
    df = df[["id", "year", "n", "w", "k", "ys"]].astype({"id": int, "year": int})
    df = df.sort_values(["id", "year"], ignore_index=True)
    firm = df.groupby("id")
    assert (firm["year"].diff().dropna() == 1).all()  # no gaps, so a shift is a lag
    for v in ("n", "w", "k", "ys"):  # logs of employment, wage, capital, industry output
        df[f"{v}L1"], df[f"{v}L2"] = firm[v].shift(1), firm[v].shift(2)
    for v in ["n", "nL1", "nL2", *X]:
        df[f"D_{v}"] = firm[v].diff()
    return df


def label(name):
    name = name.removeprefix("D_")
    if name.startswith("C(year)"):
        return name[-5:-1]
    for lag in ("1", "2"):
        if name in (f"L{lag}.n", f"nL{lag}"):
            return f"n, lag {lag}"
        if name.endswith(f"L{lag}"):
            return f"{name[:-2]}, lag {lag}"
    return {"_cons": "Constant"}.get(name, name)


def regressions(df):
    rhs = " + ".join(X)
    fits = {
        (LEVELS, 1): vm.ols(f"n ~ nL1 + nL2 + {rhs} + C(year)", data=df, vcov="iid"),
        (LEVELS, 2): vm.ols(f"n ~ nL1 + nL2 + {rhs} + C(year) + C(id)", data=df, vcov="iid"),
    }
    out = {}
    for key, fit in fits.items():
        cells = {label(x): (fit.coefficients[x], fit.std_errors[x]) for x in fit.coefficients.index}
        cells |= {"R-squared": (fit.r_squared,), "Observations": (fit.nobs,)}
        out.update({(key[0], row, key[1]): cell for row, cell in cells.items()})
    every = [f"D_{x}" for x in ("nL2", *X)]
    fit = vm.iv(f"D_n ~ {' + '.join(every)} + C(year) | D_nL1 ~ nL2", data=df, vcov="iid",
                convention="stata")  # errors with N, not N - K, as ivregress
    cells = {label(x): (fit.coefficients[x], fit.std_errors[x]) for x in fit.coefficients.index}
    cells["Observations"] = (fit.nobs,)
    out.update({(DIFF, row, 1): cell for row, cell in cells.items()})
    return out


def gmm(df):
    rhs = " + ".join(X)
    common = {"data": df, "entity": "id", "time": "year", "step": "one-step",
              "collapse": False, "small": False}
    models = {
        # gmm(L.n) iv(everything else) nolevel robust
        (DIFF, 2): dict(formula=f"n ~ {rhs} + C(year)", lags=2, exogenous=[*X, "C(year)"]),
        # gmm(L.(n w k)) iv(L(0/2).ys yr*) nolevel robust small
        (DIFF, 3): dict(formula=f"n ~ {rhs} + C(year)", lags=2,
                        exogenous=["ys", "ysL1", "ysL2", "C(year)"],
                        gmm_lags={"wL1": None, "kL1": None, "kL2": None}),
        # gmm(L.(n w k)) iv(yr*, equation(level)) robust small
        (SYSTEM, 1): dict(formula="n ~ w + wL1 + k + kL1 + C(year)", system=True,
                          exogenous={"C(year)": "level"}, gmm_lags={"wL1": None, "kL1": None}),
    }
    out = {}
    for (table, col), model in models.items():
        fit = vm.abond(**model, **common)
        factor = 1.0
        if col == 3 or table == SYSTEM:
            # The option small, as xtabond2 computed it in 2009. Today's version,
            # and small=True in verimetrics, use (N - 1)/(N - K) instead.
            N, G, K = fit.n_obs, fit.n_entities, len(fit.coefficients)
            factor = np.sqrt(N / (N - K + 1) * G / (G - 1))
        cells = {label(x): (fit.coefficients[x], fit.std_errors[x] * factor)
                 for x in fit.coefficients.index}
        sargan = vm.abond(**model, **common, vcov="iid")
        cells |= {"AR(1) test, z": (fit.ar1_stat,), "AR(2) test, z": (fit.ar2_stat,),
                  "Hansen test": (fit.hansen_j,), "Hansen test, p-value": (fit.hansen_j_pvalue,),
                  "Sargan test": (sargan.hansen_j,), "Instruments": (fit.n_instruments,),
                  "Observations": (fit.n_obs,), "Firms": (fit.n_entities,)}
        out.update({(table, row, col): cell for row, cell in cells.items()})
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


def main():
    # Expected here: the first years have no lags, and one or two year dummies are
    # redundant.
    warnings.simplefilter("ignore", vm.RowsDroppedWarning)
    warnings.simplefilter("ignore", vm.errors.CollinearityWarning)
    warnings.simplefilter("ignore", vm.errors.ConventionWarning)
    df = load_data()
    notes = ["The dependent variable n is log employment; w is the log wage, k log capital and ys "
             "log output of the industry. All models include year effects."]
    write_results(PUBLISHED, {**regressions(df), **gmm(df)}, notes)


if __name__ == "__main__":
    main()
