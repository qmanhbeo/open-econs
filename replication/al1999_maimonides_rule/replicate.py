# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>=2.3.0,<3"]
# ///
"""Replicate Tables II to VI of Angrist & Lavy (1999) with verimetrics.

"Using Maimonides' Rule to Estimate the Effect of Class Size on Scholastic
Achievement", Quarterly Journal of Economics 114(2), 533-575.

Israeli schools may not have more than 40 pupils in a class. A grade of 40 is one
class of 40; a grade of 41 becomes two classes of about 20. The paper uses these
jumps as an instrument: do pupils in smaller classes score higher?

Run:  uv run replicate.py
It downloads the data, runs the regressions, compares each number with the
printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import io
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

import verimetrics as vm

# The authors' files final5.dta (fifth grade) and final4.dta (fourth grade).
SOURCE = ("https://raw.githubusercontent.com/dipikagawande/Maimonides-IV/"
          "8c8ab6de60af71f135237e578b7afac2c61d93b4/Data/")
SHA256 = {
    5: "bf443edee9033926b4e74dc2c17a98b04405b899735bf4c372e0e6d468431a54",
    4: "73223747f5e0cbb799d1cef79c9414a85678f15b8bac16dd397f4340d45e35fd",
}

# Printed in the paper: (estimate, standard error), columns (1) to (12).
PUBLISHED = {
    "Table II: OLS estimates": {
        "Class size": [
            (".221", ".031"), ("-.031", ".026"), ("-.025", ".031"), (".322", ".039"),
            (".076", ".036"), (".019", ".044"), (".141", ".033"), ("-.053", ".028"),
            ("-.040", ".033"), (".221", ".036"), (".055", ".033"), (".009", ".039")],
        "Percent disadvantaged": [
            (), ("-.350", ".012"), ("-.351", ".013"), (), ("-.340", ".018"), ("-.332", ".018"), (),
            ("-.339", ".013"), ("-.341", ".014"), (), ("-.289", ".016"), ("-.281", ".016")],
        "Enrollment": [
            (), (), ("-.002", ".006"), (), (), (".017", ".009"), (), (), ("-.004", ".007"), (), (),
            (".014", ".008")],
        "Root MSE": [
            ("7.54",), ("6.10",), ("6.10",), ("9.36",), ("8.32",), ("8.30",), ("7.94",), ("6.65",),
            ("6.65",), ("8.66",), ("7.82",), ("7.81",)],
        "R-squared": [
            (".036",), (".369",), (".369",), (".048",), (".249",), (".252",), (".013",), (".309",),
            (".309",), (".025",), (".204",), (".207",)],
        "N": [
            ("2,019",), ("2,019",), ("2,019",), ("2,018",), ("2,018",), ("2,018",), ("2,049",),
            ("2,049",), ("2,049",), ("2,049",), ("2,049",), ("2,049",)],
    },
    "Table III, panel A: reduced-form estimates, full sample": {
        "Predicted class size": [
            (".704", ".022"), (".542", ".027"), ("-.111", ".028"), ("-.149", ".035"),
            ("-.009", ".039"), ("-.124", ".049"), (".772", ".020"), (".670", ".025"),
            ("-.085", ".031"), ("-.089", ".040"), (".038", ".037"), ("-.033", ".047")],
        "Percent disadvantaged": [
            ("-.076", ".010"), ("-.053", ".009"), ("-.360", ".012"), ("-.355", ".013"),
            ("-.354", ".017"), ("-.338", ".018"), ("-.054", ".008"), ("-.039", ".009"),
            ("-.340", ".013"), ("-.340", ".014"), ("-.292", ".016"), ("-.282", ".016")],
        "Enrollment": [
            (), (".043", ".005"), (), (".010", ".006"), (), (".031", ".009"), (), (".027", ".005"),
            (), (".001", ".007"), (), (".019", ".009")],
        "Root MSE": [
            ("4.56",), ("4.38",), ("6.07",), ("6.07",), ("8.33",), ("8.28",), ("4.20",), ("4.13",),
            ("6.64",), ("6.64",), ("7.83",), ("7.81",)],
        "R-squared": [
            (".516",), (".553",), (".375",), (".377",), (".247",), (".255",), (".561",), (".575",),
            (".311",), (".311",), (".204",), (".207",)],
        "N": [
            ("2,019",), ("2,019",), ("2,019",), ("2,019",), ("2,018",), ("2,018",), ("2,049",),
            ("2,049",), ("2,049",), ("2,049",), ("2,049",), ("2,049",)],
    },
    "Table III, panel B: reduced-form estimates, discontinuity sample": {
        "Predicted class size": [
            (".481", ".053"), (".346", ".052"), ("-.197", ".050"), ("-.202", ".054"),
            ("-.089", ".071"), ("-.154", ".077"), (".625", ".050"), (".503", ".053"),
            ("-.061", ".056"), ("-.075", ".063"), (".059", ".072"), (".012", ".080")],
        "Percent disadvantaged": [
            ("-.130", ".029"), ("-.067", ".028"), ("-.424", ".027"), ("-.422", ".029"),
            ("-.435", ".039"), ("-.405", ".042"), ("-.068", ".029"), ("-.029", ".028"),
            ("-.348", ".032"), ("-.343", ".034"), ("-.306", ".041"), ("-.291", ".043")],
        "Enrollment": [
            (), (".086", ".015"), (), (".003", ".015"), (), (".041", ".022"), (), (".063", ".014"),
            (), (".007", ".017"), (), (".024", ".022")],
        "Root MSE": [
            ("5.95",), ("5.58",), ("6.24",), ("6.24",), ("8.58",), ("8.53",), ("5.49",), ("5.26",),
            ("6.57",), ("6.57",), ("8.26",), ("8.25",)],
        "R-squared": [
            (".360",), (".437",), (".421",), (".421",), (".296",), (".305",), (".428",), (".475",),
            (".299",), (".299",), (".178",), (".182",)],
        "N": [
            ("471",), ("471",), ("471",), ("471",), ("471",), ("471",), ("415",), ("415",),
            ("415",), ("415",), ("415",), ("415",)],
    },
    "Table IV: 2SLS estimates, fifth graders": {
        "Class size": [
            ("-.158", ".040"), ("-.275", ".066"), ("-.260", ".081"), ("-.186", ".104"),
            ("-.410", ".113"), ("-.582", ".181"), ("-.013", ".056"), ("-.230", ".092"),
            ("-.261", ".113"), ("-.202", ".131"), ("-.185", ".151"), ("-.443", ".236")],
        "Percent disadvantaged": [
            ("-.372", ".014"), ("-.369", ".014"), ("-.369", ".013"), (), ("-.477", ".037"),
            ("-.461", ".037"), ("-.355", ".019"), ("-.350", ".019"), ("-.350", ".019"), (),
            ("-.459", ".049"), ("-.435", ".049")],
        "Enrollment": [
            (), (".022", ".009"), (".012", ".026"), (), (), (".053", ".028"), (), (".041", ".012"),
            (".062", ".037"), (), (), (".079", ".036")],
        "Enrollment squared/100": [
            (), (), (".005", ".011"), (), (), (), (), (), ("-.010", ".016"), (), (), ()],
        "Piecewise linear trend": [
            (), (), (), (".136", ".032"), (), (), (), (), (), (".193", ".040"), (), ()],
        "Root MSE": [
            ("6.15",), ("6.23",), ("6.22",), ("7.71",), ("6.79",), ("7.15",), ("8.34",), ("8.40",),
            ("8.42",), ("9.49",), ("8.79",), ("9.10",)],
        "N": [
            ("2019",), ("2019",), ("2019",), ("1961",), ("471",), ("471",), ("2018",), ("2018",),
            ("2018",), ("1960",), ("471",), ("471",)],
    },
    "Table V: 2SLS estimates, fourth graders": {
        "Class size": [
            ("-.110", ".040"), ("-.133", ".059"), ("-.074", ".067"), ("-.147", ".084"),
            ("-.098", ".090"), ("-.150", ".128"), (".049", ".048"), ("-.050", ".070"),
            ("-.033", ".081"), ("-.098", ".092"), (".095", ".114"), (".023", ".160")],
        "Percent disadvantaged": [
            ("-.346", ".014"), ("-.345", ".014"), ("-.346", ".014"), (), ("-.354", ".034"),
            ("-.347", ".034"), ("-.290", ".017"), ("-.284", ".017"), ("-.284", ".017"), (),
            ("-.299", ".042"), ("-.290", ".043")],
        "Enrollment": [
            (), (".005", ".008"), ("-.040", ".024"), (), (), (".017", ".022"), (),
            ("-.020", ".010"), (".007", ".029"), (), (), (".023", ".028")],
        "Enrollment squared/100": [
            (), (), (".021", ".011"), (), (), (), (), (), (".006", ".014"), (), (), ()],
        "Piecewise linear trend": [
            (), (), (), (".100", ".026"), (), (), (), (), (), (".130", ".028"), (), ()],
        "Root MSE": [
            ("6.65",), ("6.66",), ("6.63",), ("8.02",), ("6.64",), ("6.69",), ("7.82",), ("7.82",),
            ("7.82",), ("8.65",), ("8.23",), ("8.24",)],
        "N": [
            ("2049",), ("2049",), ("2049",), ("2001",), ("415",), ("415",), ("2049",), ("2049",),
            ("2049",), ("2001",), ("415",), ("415",)],
    },
    "Table VI: 2SLS with dummy instruments, discontinuity samples": {
        "Class size": [
            ("-.687", ".197"), ("-.588", ".198"), ("-.451", ".236"), ("-.596", ".254"),
            ("-.395", ".254"), ("-.270", ".281"), ("-.175", ".130"), ("-.234", ".157"),
            ("-.380", ".205"), (".018", ".162"), ("-.118", ".202"), ("-.247", ".234")],
        "Percent disadvantaged": [
            ("-.464", ".039"), ("-.452", ".045"), (), ("-.433", ".050"), ("-.416", ".058"), (),
            ("-.350", ".034"), ("-.372", ".043"), (), ("-.291", ".043"), ("-.323", ".055"), ()],
        "Segment 1": [
            ("-5.09", "2.40"), ("-4.54", "2.59"), ("-10.7", "3.19"), ("-7.54", "3.07"),
            ("-6.94", "3.34"), ("-12.6", "3.80"), ("-1.62", "1.77"), ("-2.67", "2.23"),
            ("-6.94", "2.90"), ("-1.89", "2.21"), ("-3.57", "2.87"), ("-7.31", "3.31")],
        "Segment 2": [
            ("-1.64", "1.41"), ("-2.18", "1.64"), ("-2.96", "2.00"), ("-1.57", "1.83"),
            ("-2.17", "2.14"), ("-2.89", "2.41"), ("-1.52", "1.24"), ("-2.16", "1.59"),
            ("-3.83", "2.10"), ("-1.15", "1.56"), ("-2.50", "2.07"), ("-3.96", "2.39")],
        "Root MSE": [
            ("7.46",), ("7.24",), ("8.67",), ("9.41",), ("9.14",), ("10.2",), ("6.72",), ("6.70",),
            ("8.30",), ("8.25",), ("8.53",), ("9.52",)],
        "N": [
            ("471",), ("302",), ("302",), ("471",), ("302",), ("302",), ("415",), ("265",),
            ("265",), ("415",), ("265",), ("265",)],
    },
}


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_grade(grade):
    """Sample and variables, following the authors' Stata programs."""
    df = pd.read_stata(io.BytesIO(download(f"{SOURCE}final{grade}.dta", SHA256[grade])),
                       convert_categoricals=False)
    # One fifth-grade class has impossible scores (188 and 181 of 100), backed out
    # by the data's authors from its school's average. The printed tables come out
    # with that average itself (see the README).
    for score, takers, school in (("avgverb", "verbsize", f"mrkgrm{grade}"),
                                  ("avgmath", "mathsize", f"mrkmth{grade}")):
        df[score] = df[score].where(~(df[score] > 100), df[school])
        df[score] = df[score].where(df[takers] != 0)
    df = df[df["classize"].between(2, 44) & (df["c_size"] > 5)
            & (df["c_leom"] == 1) & (df["c_pik"] < 3)]
    e = df["c_size"].astype(float)  # enrollment in the grade in September
    df = df.assign(
        reading=df["avgverb"], math=df["avgmath"], size=df["classize"].astype(float),
        pd=df["tipuach"], enrollment=e, enrollment2=e**2 / 100,
        rule=e / ((e - 1) // 40 + 1),  # class size if the rule is followed
        trend=np.select([e <= 40, e <= 80, e <= 120, e <= 160],
                        [e, 20 + e / 2, 100 / 3 + e / 3, 130 / 3 + e / 4], np.nan),
        gap=np.minimum.reduce([(e - cut).abs() for cut in (40.5, 80.5, 120.5)]),
        seg1=e.between(36, 45).astype(int), seg2=e.between(76, 85).astype(int),
        seg3=e.between(116, 125).astype(int), small=0,
    )
    return df.assign(small=(df["rule"] < 32).astype(int)).dropna(subset=["reading"])


def moulton(residuals, regressors, school):
    """Moulton (1986) factors for classical errors correlated within schools.

    As in the authors' program: 1 + (V(m)/mean(m) + mean(m) - 1) * rho_e * rho_x,
    where m is the number of classes in a school and rho_x is computed on each
    regressor after the others have been partialled out.
    """
    m = school.groupby(school).transform("size")
    sizes = school.value_counts()
    pairs = (m - 1).sum()

    def correlation(v, df):
        within = v.groupby(school).sum().pow(2).sum() - (v**2).sum()
        return within / pairs / ((v**2).sum() / df)

    n, k = len(residuals), regressors.shape[1] + 1
    rho_e = correlation(residuals, n - k)
    spread = sizes.var() / sizes.mean() + sizes.mean() - 1
    out = {}
    for x in regressors:
        others = " + ".join(c for c in regressors if c != x) or "1"
        partial = vm.ols(f"{x} ~ {others}", data=regressors).residuals
        out[x] = np.sqrt(1 + spread * rho_e * correlation(partial, n - k - 1))
    return out


def fit_column(df, outcome, regressors, instruments=()):
    """OLS, or 2SLS with class size instrumented. Returns the table's cells."""
    used = df.dropna(subset=[outcome, *regressors]).reset_index(drop=True)
    X = used[list(regressors)]
    exog = [x for x in regressors if x != "size"]
    if instruments:
        fit = vm.iv(f"{outcome} ~ {' + '.join(exog)} | size ~ {' + '.join(instruments)}",
                    data=used, vcov="iid", convention="r")
        first = vm.ols(f"size ~ {' + '.join([*instruments, *exog])}", data=used)
        X = X.assign(size=used["size"] - first.residuals)
    else:
        fit = vm.ols(f"{outcome} ~ {' + '.join(regressors)}", data=used, vcov="iid")
    factor = moulton(fit.residuals, X, used["schlcode"])
    cells = {LABELS[x]: (fit.coefficients[x], fit.std_errors[x] * factor[x]) for x in regressors}
    k = len(regressors) + 1
    cells["Root MSE"] = (np.sqrt((fit.residuals**2).sum() / (len(used) - k)),)
    cells["N"] = (len(used),)
    if not instruments:
        cells["R-squared"] = (fit.r_squared,)
    return cells


LABELS = {"size": "Class size", "rule": "Predicted class size", "pd": "Percent disadvantaged",
          "enrollment": "Enrollment", "enrollment2": "Enrollment squared/100",
          "trend": "Piecewise linear trend", "seg1": "Segment 1", "seg2": "Segment 2"}


def estimate():
    out = {}
    grades = {g: load_grade(g) for g in (5, 4)}
    near = {g: {w: df[df["gap"] < w] for w in (5, 3)} for g, df in grades.items()}

    def add(table, col, cells):
        out.update({(table, row, col): cell for row, cell in cells.items()})

    II, III_A, III_B, IV, V, VI = PUBLISHED
    controls = ([], ["pd"], ["pd", "enrollment"])
    models = [(g, y, c) for g in (5, 4) for y in ("reading", "math") for c in controls]
    for col, (g, y, c) in enumerate(models, start=1):
        add(II, col, fit_column(grades[g], y, ["size", *c]))

    models = [(g, y, c) for g in (5, 4) for y in ("size", "reading", "math") for c in controls[1:]]
    for col, (g, y, c) in enumerate(models, start=1):
        add(III_A, col, fit_column(grades[g], y, ["rule", *c]))
        add(III_B, col, fit_column(near[g][5], y, ["rule", *c]))

    for table, g in ((IV, 5), (V, 4)):
        samples = [(grades[g], c) for c in (["pd"], ["pd", "enrollment"],
                                            ["pd", "enrollment", "enrollment2"], ["trend"])]
        samples += [(near[g][5], ["pd"]), (near[g][5], ["pd", "enrollment"])]
        for col, (y, (df, c)) in enumerate(
                [(y, s) for y in ("reading", "math") for s in samples], start=1):
            add(table, col, fit_column(df, y, ["size", *c], ["rule"]))

    # Instruments: the rule predicts a class under 32 pupils, by segment.
    dummies = ["small:seg1", "small:seg2", "small:seg3"]
    models = [(g, y, w, c) for g in (5, 4) for y in ("reading", "math")
              for w, c in ((5, ["pd"]), (3, ["pd"]), (3, []))]
    for col, (g, y, w, c) in enumerate(models, start=1):
        add(VI, col, fit_column(near[g][w], y, ["size", *c, "seg1", "seg2"], dummies))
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
    notes = ["Columns as in the paper. Table II: fifth grade reading (1)-(3) and math (4)-(6), "
             "fourth grade (7)-(12). Table III: class size, reading and math, fifth then fourth "
             "grade. Tables IV and V: reading (1)-(6), math (7)-(12); (5)-(6) and (11)-(12) use "
             "schools within 5 pupils of a cutoff. The unit is the class. Standard errors use "
             "Moulton's correction for classes in the same school."]
    write_results(PUBLISHED, estimate(), notes)


if __name__ == "__main__":
    main()
