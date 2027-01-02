# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>=2.3.0,<3"]
# ///
"""Replicate Tables III to VIII of Angrist & Krueger (1991) with verimetrics.

"Does Compulsory School Attendance Affect Schooling and Earnings?", Quarterly
Journal of Economics 106(4), 979-1014.

Children born early in the year start school older and may leave after fewer
years of it. What does that say about the return to education?

Run:  uv run replicate.py
It downloads the data (39 MB), runs the 46 regressions (about 4 minutes, 4 GB of
memory), compares each number with the printed one, and writes results/tables.md
and results/comparison.csv.
"""
import hashlib
import io
import warnings
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

import verimetrics as vm

# The authors' census extract (NEW7080.dta), from a pinned copy.
DATA_URL = (
    "https://raw.githubusercontent.com/winsup/angrist_krueger_1991/"
    "58de76e8c6c17c7ecc68894f45a592c4c8f95f37/raw_data.dta"
)
DATA_SHA256 = "ddd8bf29d9bae5250807d02cd7dc1b908e100a799e02bbf88ea523881956ac16"
COLUMNS = {
    "v2": "age", "v4": "education", "v5": "enocent", "v6": "esocent", "v9": "log_wage",
    "v10": "married", "v11": "midatl", "v12": "mt", "v13": "neweng", "v16": "census",
    "v17": "state", "v18": "quarter", "v19": "race", "v20": "smsa", "v21": "soatl",
    "v24": "wnocent", "v25": "wsocent", "v27": "year",
}

# Printed in the paper: (coefficient, standard error), or (chi-squared, degrees of
# freedom) in the last rows. Odd columns are OLS, even ones 2SLS.
PUBLISHED = {
    "Table III: Wald estimates": {
        "Log weekly wage": [
            ("5.1484",), ("5.1574",), ("-0.00898", "0.00301"), ("5.8916",), ("5.9027",),
            ("-0.01110", "0.00274")],
        "Education": [
            ("11.3996",), ("11.5252",), ("-0.1256", "0.0155"), ("12.6881",), ("12.7969",),
            ("-0.1088", "0.0132")],
        "Wald estimate of return": [
            (), (), ("0.0715", "0.0219"), (), (), ("0.1020", "0.0239")],
        "OLS return": [
            (), (), ("0.0801", "0.0004"), (), (), ("0.0709", "0.0003")],
    },
    "Table IV: men born 1920-1929, 1970 census": {
        "Education": [
            ("0.0802", "0.0004"), ("0.0769", "0.0150"), ("0.0802", "0.0004"),
            ("0.1310", "0.0334"), ("0.0701", "0.0004"), ("0.0669", "0.0151"),
            ("0.0701", "0.0004"), ("0.1007", "0.0334")],
        "Race (1 = black)": [
            (), (), (), (), ("0.2980", "0.0043"), ("-0.3055", "0.0353"), ("-0.2980", "0.0043"),
            ("-0.2271", "0.0776")],
        "SMSA (1 = center city)": [
            (), (), (), (), ("0.1343", "0.0026"), ("0.1362", "0.0092"), ("0.1343", "0.0026"),
            ("0.1163", "0.0198")],
        "Married (1 = married)": [
            (), (), (), (), ("0.2928", "0.0037"), ("0.2941", "0.0072"), ("0.2928", "0.0037"),
            ("0.2804", "0.0141")],
        "Age": [
            (), (), ("0.1446", "0.0676"), ("0.1409", "0.0704"), (), (), ("0.1162", "0.0652"),
            ("0.1170", "0.0662")],
        "Age-squared": [
            (), (), ("-0.0015", "0.0007"), ("-0.0014", "0.0008"), (), (),
            ("-0.0013", "0.0007"), ("-0.0012", "0.0007")],
        "chi-squared [dof]": [
            (), ("36.0", "29"), (), ("25.6", "27"), (), ("34.2", "29"), (), ("28.8", "27")],
    },
    "Table V: men born 1930-1939, 1980 census": {
        "Education": [
            ("0.0711", "0.0003"), ("0.0891", "0.0161"), ("0.0711", "0.0003"),
            ("0.0760", "0.0290"), ("0.0632", "0.0003"), ("0.0806", "0.0164"),
            ("0.0632", "0.0003"), ("0.0600", "0.0299")],
        "Race (1 = black)": [
            (), (), (), (), ("-0.2575", "0.0040"), ("-0.2302", "0.0261"),
            ("-0.2575", "0.0040"), ("-0.2626", "0.0458")],
        "SMSA (1 = center city)": [
            (), (), (), (), ("0.1763", "0.0029"), ("0.1581", "0.0174"), ("0.1763", "0.0029"),
            ("0.1797", "0.0305")],
        "Married (1 = married)": [
            (), (), (), (), ("0.2479", "0.0032"), ("0.2440", "0.0049"), ("0.2479", "0.0032"),
            ("0.2486", "0.0073")],
        "Age": [
            (), (), ("-0.0772", "0.0621"), ("-0.0801", "0.0645"), (), (),
            ("-0.0760", "0.0604"), ("-0.0741", "0.0626")],
        "Age-squared": [
            (), (), ("0.0008", "0.0007"), ("0.0008", "0.0007"), (), (), ("0.0008", "0.0007"),
            ("0.0007", "0.0007")],
        "chi-squared [dof]": [
            (), ("25.4", "29"), (), ("23.1", "27"), (), ("22.5", "29"), (), ("19.6", "27")],
    },
    "Table VI: men born 1940-1949, 1980 census": {
        "Education": [
            ("0.0573", "0.0003"), ("0.0553", "0.0138"), ("0.0573", "0.0003"),
            ("0.0948", "0.0223"), ("0.0520", "0.0003"), ("0.0393", "0.0145"),
            ("0.0521", "0.0003"), ("0.0779", "0.0239")],
        "Race (1 = black)": [
            (), (), (), (), ("-0.2107", "0.0032"), ("-0.2266", "0.0183"),
            ("-0.2108", "0.0032"), ("-0.1786", "0.0296")],
        "SMSA (1 = center city)": [
            (), (), (), (), ("0.1418", "0.0023"), ("0.1535", "0.0135"), ("0.1419", "0.0023"),
            ("0.1182", "0.0220")],
        "Married (1 = married)": [
            (), (), (), (), ("0.2445", "0.0022"), ("0.2442", "0.0022"), ("0.2444", "0.0022"),
            ("0.2450", "0.0023")],
        "Age": [
            (), (), ("0.1800", "0.0389"), ("0.1325", "0.0486"), (), (), ("0.1518", "0.0379"),
            ("0.1215", "0.0474")],
        "Age-squared": [
            (), (), ("0.0023", "0.0006"), ("0.0016", "0.0007"), (), (), ("0.0019", "0.0005"),
            ("0.0015", "0.0007")],
        "chi-squared [dof]": [
            (), ("101.6", "29"), (), ("49.1", "27"), (), ("93.6", "29"), (), ("50.6", "27")],
    },
    "Table VII: men born 1930-1939, 180 instruments": {
        "Education": [
            ("0.0673", "0.0003"), ("0.0928", "0.0093"), ("0.0673", "0.0003"),
            ("0.0907", "0.0107"), ("0.0628", "0.0003"), ("0.0831", "0.0095"),
            ("0.0628", "0.0003"), ("0.0811", "0.0109")],
        "Race (1 = black)": [
            (), (), (), (), ("-0.2547", "0.0043"), ("-0.2333", "0.0109"),
            ("-0.2547", "0.0043"), ("-0.2354", "0.0122")],
        "SMSA (1 = center city)": [
            (), (), (), (), ("0.1705", "0.0029"), ("0.1511", "0.0095"), ("0.1705", "0.0029"),
            ("0.1531", "0.0107")],
        "Married (1 = married)": [
            (), (), (), (), ("0.2487", "0.0032"), ("0.2435", "0.0040"), ("0.2487", "0.0032"),
            ("0.2441", "0.0042")],
        "Age": [
            (), (), ("-0.0757", "0.0617"), ("-0.0880", "0.0624"), (), (),
            ("-0.0778", "0.0603"), ("-0.0876", "0.0609")],
        "Age-squared": [
            (), (), ("0.0008", "0.0007"), ("0.0009", "0.0007"), (), (), ("0.0008", "0.0007"),
            ("0.0009", "0.0007")],
        "chi-squared [dof]": [
            (), ("163", "179"), (), ("161", "177"), (), ("164", "179"), (), ("162", "177")],
    },
    "Table VIII: black men born 1930-1939, 180 instruments": {
        "Education": [
            ("0.0672", "0.0013"), ("0.0635", "0.0185"), ("0.0671", "0.0003"),
            ("0.0555", "0.0199"), ("0.0576", "0.0013"), ("0.0461", "0.0187"),
            ("0.0576", "0.0013"), ("0.0391", "0.0199")],
        "SMSA (1 = center city)": [
            (), (), (), (), ("0.1885", "0.0142"), ("0.2053", "0.0308"), ("0.1884", "0.0142"),
            ("0.2155", "0.0324")],
        "Married (1 = married)": [
            (), (), (), (), ("0.2216", "0.0193"), ("0.2272", "0.0136"), ("0.2216", "0.0100"),
            ("0.2307", "0.0140")],
        "Age": [
            (), (), ("-0.0309", "0.2538"), ("-0.3274", "0.2560"), (), (),
            ("-0.2978", "0.0032"), ("-0.3237", "0.2497")],
        "Age-squared": [
            (), (), ("0.0033", "0.0028"), ("0.0035", "0.0028"), (), (), ("0.0032", "0.0027"),
            ("0.0035", "0.0028")],
        "chi-squared [dof]": [
            (), ("184", "176"), (), ("181", "173"), (), ("178", "176"), (), ("175", "173")],
    },
}

COVARIATES = (
    " + race + center_city + married"
    " + neweng + midatl + enocent + wnocent + soatl + esocent + wsocent + mt"
)
TERMS = {
    "Education": "education", "Race (1 = black)": "race", "SMSA (1 = center city)": "center_city",
    "Married (1 = married)": "married", "Age": "age", "Age-squared": "I(age ** 2)",
}


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_data():
    df = pd.read_stata(io.BytesIO(download(DATA_URL, DATA_SHA256)), columns=list(COLUMNS))
    df = df.rename(columns=COLUMNS).astype(float)
    # The 1970 and 1980 extracts write years with and without the century.
    df["year"] = df["year"].where(df["year"] < 1900, df["year"] - 1900)
    df["age"] = df["age"].where(df["census"] != 80, df["age"] - 1900)  # in quarters of a year
    df["center_city"] = 1 - df["smsa"]  # the file codes 1 as outside one
    df["first"] = (df["quarter"] == 1).astype(float)
    return df


def wald(table, df):
    """Table III: men born in the first quarter against the rest of the year."""
    out = {}
    for start, decade in ((1, 20), (4, 30)):
        men = df[df["year"].between(decade, decade + 9)]
        for row, name in (("Log weekly wage", "log_wage"), ("Education", "education")):
            r = vm.ols(f"{name} ~ first", data=men, vcov="iid")
            rest, gap = r.coefficients["Intercept"], r.coefficients["first"]
            out[table, row, start] = (rest + gap,)
            out[table, row, start + 1] = (rest,)
            out[table, row, start + 2] = (gap, r.std_errors["first"])
        for row, r in (
            ("Wald estimate of return",
             vm.iv("log_wage ~ 1 | education ~ first", data=men, vcov="iid")),
            ("OLS return", vm.ols("log_wage ~ education", data=men, vcov="iid")),
        ):
            out[table, row, start + 2] = (r.coefficients["education"], r.std_errors["education"])
    return out


def returns(table, men, states=False, covariates=COVARIATES):
    """Tables IV to VIII: eight regressions of log weekly wages on education."""
    base = "C(year)" + (" + C(state)" if states else "")
    instruments = "C(quarter):C(year)" + (" + C(quarter):C(state)" if states else "")
    out = {}
    for i, controls in enumerate(("", " + age + I(age ** 2)")):
        for j, more in enumerate(("", covariates)):
            col = 1 + 2 * i + 4 * j
            exog = base + controls + more
            ols = vm.ols(f"log_wage ~ education + {exog}", data=men, vcov="iid")
            iv = vm.iv(f"log_wage ~ {exog} | education ~ {instruments}", data=men, vcov="iid")
            for c, r in ((col, ols), (col + 1, iv)):
                for row, term in TERMS.items():
                    if term in r.coefficients:
                        out[table, row, c] = (r.coefficients[term], r.std_errors[term])
            out[table, "chi-squared [dof]", col + 1] = (iv.hansen_j_stat, iv.hansen_j_dof)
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
    # The quarter and year dummies overlap; iv() says which instruments it leaves out.
    warnings.simplefilter("ignore", vm.CollinearityWarning)
    df = load_data()
    thirties = df[df["year"].between(30, 39)]
    iii, iv, v, vi, vii, viii = PUBLISHED
    estimates = {
        **wald(iii, df),
        **returns(iv, df[df["year"].between(20, 29)]),
        **returns(v, thirties),
        **returns(vi, df[df["year"].between(40, 49)]),
        **returns(vii, thirties, states=True),
        **returns(viii, thirties[thirties["race"] == 1], states=True,
                  covariates=COVARIATES.replace(" + race", "")),
    }
    notes = [
        "Table III columns: (1) born in the first quarter, (2) born later, (3) difference, men "
        "born 1920-1929; (4)-(6) the same, men born 1930-1939.", "",
        "Tables IV to VIII columns: (1) OLS and (2) 2SLS with year-of-birth dummies; (3), (4) "
        "also age and age squared; (5), (6) race, city, marriage and region instead; (7), (8) "
        "all of them. The instruments are quarter of birth times year of birth, and in Tables "
        "VII and VIII also quarter times state of birth."]
    write_results(PUBLISHED, estimates, notes)


if __name__ == "__main__":
    main()
