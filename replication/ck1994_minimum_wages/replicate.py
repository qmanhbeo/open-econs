# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>=2.1.0,<3", "pyreadr", "scipy"]
# ///
"""Replicate Tables 3 and 4 of Card & Krueger (1994) with verimetrics.

"Minimum Wages and Employment: A Case Study of the Fast-Food Industry in New
Jersey and Pennsylvania", American Economic Review 84(4), 772-793.

New Jersey raised its minimum wage in April 1992 and Pennsylvania did not. Did
fast-food restaurants in New Jersey cut jobs?

Run:  uv run replicate.py
It downloads the data, runs the regressions, compares each number with the
printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyreadr
from scipy.stats import f as f_dist

import verimetrics as vm

# The authors' survey (public.dat), as packaged in iangow/lmwr (MIT licence).
DATA_URL = (
    "https://raw.githubusercontent.com/iangow/lmwr/"
    "504c31ea18bab84cc27a3ec742f2f1054b3249d6/data/cardkrueger.rda"
)
DATA_SHA256 = "9efe776a84281463111cddc13577795a49c2b1327b3f40cbab63ee62fe3017c4"

# Printed in the paper: (coefficient, standard error). Table 3 columns are
# Pennsylvania, New Jersey, the difference, then New Jersey stores by starting
# wage ($4.25, $4.26-4.99, $5.00 or more) and low-high, middle-high differences.
TABLE_3 = "Table 3: average full-time-equivalent employment per store"
TABLE_4 = "Table 4: change in employment, regressions"
PUBLISHED = {
    TABLE_3: {
        "Before": [("23.33", "1.35"), ("20.44", "0.51"), ("-2.89", "1.44"), ("19.56", "0.77"),
                   ("20.08", "0.84"), ("22.25", "1.14"), ("-2.69", "1.37"), ("-2.17", "1.41")],
        "After": [("21.17", "0.94"), ("21.03", "0.52"), ("-0.14", "1.07"), ("20.88", "1.01"),
                  ("20.96", "0.76"), ("20.21", "1.03"), ("0.67", "1.44"), ("0.75", "1.27")],
        "Change in means": [("-2.16",), ("0.59",), ("2.76",)],
        "Change, balanced sample": [
            ("-2.28", "1.25"), ("0.47", "0.48"), ("2.75", "1.34"), ("1.21", "0.82"),
            ("0.71", "0.69"), ("-2.16", "1.01"), ("3.36", "1.30"), ("2.87", "1.22")],
        "Change, closed stores set to 0": [
            ("-2.28", "1.25"), ("0.23", "0.49"), ("2.51", "1.35"), ("0.90", "0.87"),
            ("0.49", "0.69"), ("-2.39", "1.02"), ("3.29", "1.34"), ("2.88", "1.23")],
    },
    TABLE_4: {
        "New Jersey": [("2.33", "1.19"), ("2.30", "1.20"), (), (), ()],
        "Initial wage gap": [(), (), ("15.65", "6.08"), ("14.92", "6.21"), ("11.91", "7.39")],
        "Standard error of regression": [("8.79",), ("8.78",), ("8.76",), ("8.76",), ("8.75",)],
        "P-value for controls": [(), ("0.34",), (), ("0.44",), ("0.40",)],
    },
}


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
    df = read_rda(download(DATA_URL, DATA_SHA256), "cardkrueger")
    # Full-time equivalents: full-timers and managers, plus half the part-timers.
    df["before"] = df["empft"] + df["nmgrs"] + 0.5 * df["emppt"]
    df["after"] = df["empft2"] + df["nmgrs2"] + 0.5 * df["emppt2"]
    df["change"] = df["after"] - df["before"]
    # Four stores were temporarily closed at the second interview.
    closed = df["status2"].isin([2, 4, 5])
    df["change0"] = df["after"].mask(closed, 0.0) - df["before"]
    # How far the starting wage must rise to reach $5.05 (0 in Pennsylvania).
    gap = ((5.05 - df["wage_st"]) / df["wage_st"]).clip(lower=0)
    df["gap"] = gap.where(df["state"] == 1, 0.0).where(df["wage_st"].notna())
    df["wage_group"] = np.select(
        [df["wage_st"] == 4.25, df["wage_st"] >= 5, df["wage_st"].notna()],
        ["low", "high", "middle"], default="unknown")
    return df


def table_3(df):
    out = {}
    jersey = df[(df["state"] == 1) & (df["wage_group"] != "unknown")]
    variables = {"Before": "before", "After": "after", "Change, balanced sample": "change",
                 "Change, closed stores set to 0": "change0"}
    for row, y in variables.items():
        fits = [  # (model, coefficient); robust errors give sd / sqrt(n) for a group mean
            (vm.ols(f"{y} ~ 1", data=df[df["state"] == 0]), "Intercept"),
            (vm.ols(f"{y} ~ 1", data=df[df["state"] == 1]), "Intercept"),
            (vm.ols(f"{y} ~ state", data=df), "state"),
        ]
        for group in ("low", "middle", "high"):
            part = jersey[jersey["wage_group"] == group]
            fits.append((vm.ols(f"{y} ~ 1", data=part), "Intercept"))
        for group in ("low", "middle"):
            pair = jersey[jersey["wage_group"].isin([group, "high"])]
            pair = pair.assign(dummy=(pair["wage_group"] == group).astype(int))
            fits.append((vm.ols(f"{y} ~ dummy", data=pair), "dummy"))
        for col, (fit, name) in enumerate(fits, start=1):
            out[TABLE_3, row, col] = (fit.coefficients[name], fit.std_errors[name])

    # The textbook difference-in-differences, on the two survey waves stacked.
    stacked = pd.concat([df.assign(post=0, fte=df["before"]), df.assign(post=1, fte=df["after"])])
    did = vm.did("fte ~ state*post", data=stacked, treatment="state", post="post", cluster="sheet")
    b = did.tidy().set_index("term")["estimate"]
    for col, value in enumerate((b["post"], b["post"] + b["state:post"], b["state:post"]), start=1):
        out[TABLE_3, "Change in means", col] = (value,)
    return out


def table_4(df):
    # Stores with employment and starting wages in both waves; stores that closed
    # for good have no second wage but stay in, with zero employment.
    permanently_closed = df["status2"] == 3
    sample = df[df["change"].notna() & df["wage_st"].notna()
                & (df["wage_st2"].notna() | permanently_closed)]
    chain = " + C(chain) + co_owned"
    region = " + centralj + southj + pa1 + pa2"
    models = [("state", ""), ("state", chain), ("gap", ""), ("gap", chain), ("gap", chain + region)]
    out, short, fits = {}, {}, []
    for col, (x, controls) in enumerate(models, start=1):
        fit = vm.ols(f"change ~ {x}{controls}", data=sample, vcov="iid")
        fits.append(fit)
        row = "New Jersey" if x == "state" else "Initial wage gap"
        out[TABLE_4, row, col] = (fit.coefficients[x], fit.std_errors[x])
        out[TABLE_4, "Standard error of regression", col] = (fit.rsd,)
        ssr = fit.rsd**2 * fit.df_resid
        if not controls:
            short[x] = (ssr, fit.df_resid)
        else:  # F test that all controls are zero
            ssr0, df0 = short[x]
            k = df0 - fit.df_resid
            f_stat = (ssr0 - ssr) / k / (ssr / fit.df_resid)
            out[TABLE_4, "P-value for controls", col] = (f_dist.sf(f_stat, k, fit.df_resid),)
    assert fit.nobs == 357  # as the paper reports
    manuscript_table_4(fits)
    return out


def manuscript_table_4(fits):
    """Table 4 as a reader would put it in a paper, built with vm.etable, in
    LaTeX. Table 3 is a table of means and differences, not regressions, so
    etable has no version of it."""
    table = vm.etable(fits, keep=["state", "gap"], digits=2, stats=("nobs",),
                      labels={"state": "New Jersey dummy", "gap": "Initial wage gap"})
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    (results / "table4.tex").write_text(
        table.to_latex(caption="Table 4, reduced-form models for the change in employment",
                       label="tab:ck4") + "\n", encoding="utf-8")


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
    df = load_data()
    notes = [
        "Table 3 columns: (1) Pennsylvania; (2) New Jersey; (3) difference; (4)-(6) New Jersey "
        "stores paying $4.25, $4.26-4.99, and $5.00 or more before the change; (7) low minus "
        "high; (8) middle minus high.", "",
        "Table 4 columns: (1), (3) no controls; (2), (4) chain and ownership; (5) also region. "
        "357 stores."]
    write_results(PUBLISHED, {**table_3(df), **table_4(df)}, notes)


if __name__ == "__main__":
    main()
