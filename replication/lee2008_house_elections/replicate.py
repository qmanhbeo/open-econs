# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>2.2.0,<3", "pyreadr"]
# ///
"""Replicate Lee (2008) and Imbens-Kalyanaraman's RD estimates on his data, with verimetrics.

Lee, D. S. (2008), "Randomized experiments from non-random selection in U.S.
House elections", Journal of Econometrics 142(2), 675-697.
Imbens, G. and K. Kalyanaraman (2010), "Optimal bandwidth choice for the
regression discontinuity estimator", cemmap working paper CWP05/10.

Does a party that barely wins a House seat do better in the next election than
one that barely loses? The running variable is the Democrats' margin of victory
in election t; the outcome is their vote share in election t+1.

Run:  uv run replicate.py   (a few seconds)
It downloads the data (100 KB), runs the regressions, compares each number with
the printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import tempfile
import warnings
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyreadr

import verimetrics as vm

# Lee's 6,558 elections, as packaged in the R package RATest (GPL-2/3).
DATA_URL = (
    "https://raw.githubusercontent.com/cran/RATest/"
    "48cb839f57af38156f2d6001d1dd5117f0da8abe/data/lee2008.rda"
)
DATA_SHA256 = "fb6faeebe4193c91607fccbf76d6228c1eb88687bdfee9ec69d1ad68df52c95f"

OUTCOME, RUNNING = "demsharenext", "difdemshare"
EXPERIENCE = ["demofficeexp", "othofficeexp", "demelectexp", "othelectexp"]
COVARIATES = ["demshareprev", "demwinprev", *EXPERIENCE]

# Lee (2008), Table II. Printed: (estimate, standard error). The standard errors
# are clustered by state, district and decade; the public data has no such
# identifier, so only the estimates are compared (see README).
TABLE_II = "Lee (2008), Table II: effect of winning election t (4th-order polynomial)"
LEE_PUBLISHED = {
    "Victory, election t": ["0.077", "0.078", "0.077", "0.077", "0.078", "0.081",
                            "0.079", "-0.002"],
    "Dem. vote share, t-1": [None, "0.293", None, None, "0.298", None, None, None],
    "Dem. win, t-1": [None, "-0.017", None, None, "-0.006", None, "-0.175", "0.240"],
    "Dem. political experience": [None, None, "-0.001", None, "0.000", None, "-0.002", "0.002"],
    "Opp. political experience": [None, None, "0.001", None, "0.000", None, "-0.008", "0.011"],
    "Dem. electoral experience": [None, None, None, "-0.001", "-0.003", None, "-0.003", "0.000"],
    "Opp. electoral experience": [None, None, None, "0.001", "0.003", None, "0.011", "-0.011"],
}
ROW_TERM = {"Victory, election t": "D", "Dem. vote share, t-1": "demshareprev",
            "Dem. win, t-1": "demwinprev", "Dem. political experience": "demofficeexp",
            "Opp. political experience": "othofficeexp",
            "Dem. electoral experience": "demelectexp",
            "Opp. electoral experience": "othelectexp"}

# Imbens and Kalyanaraman (2010), Table 1, "RD estimates and bandwidths for Lee
# Data". Printed: bandwidth, estimate (standard error).
TABLE_1 = "Imbens-Kalyanaraman (2010), Table 1: local linear RD on Lee's data"
IK_PUBLISHED = [
    # (procedure, h, estimate, se); h is None for the global polynomials.
    ("IK bandwidth, h_opt", "0.3005", "0.0801", "0.0083"),
    ("IK without regularization", "0.3042", "0.0802", "0.0082"),
    ("IK, density by normal kernel", "0.3004", "0.0801", "0.0083"),
    ("IK, separate cubics for m3", "0.2847", "0.0795", "0.0085"),
    ("IK, homoskedastic variance", "0.3006", "0.0801", "0.0083"),
    ("DesJardins-McCall", "0.3105", "0.0804", "0.0081"),
    ("Ludwig-Miller cross-validation", "0.3250", "0.0810", "0.0080"),
    ("Global linear", None, "0.1182", "0.0056"),
    ("Global quadratic", None, "0.0519", "0.0080"),
    ("Global cubic", None, "0.1115", "0.0105"),
    ("Global quartic", None, "0.0766", "0.0131"),
    ("Global quintic", None, "0.0433", "0.0157"),
]
# Not reproduced: the uniform-kernel row (h 0.4721), because rdd() has only the
# triangular kernel.


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_data():
    raw = download(DATA_URL, DATA_SHA256)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lee2008.rda"
        path.write_bytes(raw)
        df = pyreadr.read_r(str(path))["lee2008"]
    assert len(df) == 6558
    df["x"] = df[RUNNING]
    df["D"] = (df["x"] >= 0).astype(float)
    return df


def polynomial(order):
    """Polynomial in the margin with every term interacted with victory."""
    terms = [f"I(x**{k})" for k in range(1, order + 1)]
    return " + ".join(terms + [f"D:{t}" for t in terms])


def lee_table(df):
    """Lee's Table II: OLS with a 4th-order polynomial on each side."""
    poly = polynomial(4)
    exp = " + ".join(EXPERIENCE)
    fits = {
        1: (OUTCOME, ""),
        2: (OUTCOME, "demshareprev + demwinprev"),
        3: (OUTCOME, "demofficeexp + othofficeexp"),
        4: (OUTCOME, "demelectexp + othelectexp"),
        5: (OUTCOME, " + ".join(COVARIATES)),
    }
    data = df.copy()
    # Column 6: residuals of next vote share on all covariates.
    data["residual"] = vm.ols(f"{OUTCOME} ~ {' + '.join(COVARIATES)}", data=data).residuals
    # Column 7: first difference of the vote share; column 8: vote share in t-1.
    data["first_difference"] = data[OUTCOME] - data["demshareprev"]
    fits[6] = ("residual", "")
    fits[7] = ("first_difference", f"demwinprev + {exp}")
    fits[8] = ("demshareprev", f"demwinprev + {exp}")
    estimates, models = {}, []
    for col, (y, covariates) in fits.items():
        rhs = f"D + {poly}" + (f" + {covariates}" if covariates else "")
        fit = vm.ols(f"{y} ~ {rhs}", data=data)
        assert fit.nobs == 6558
        models.append(fit)
        for row, term in ROW_TERM.items():
            if term in fit.coefficients.index:
                estimates[TABLE_II, row, col] = (fit.coefficients[term],)
    manuscript_table_ii(models)
    return estimates


def manuscript_table_ii(models):
    """Lee's Table II as a reader would put it in a paper, built with
    vm.etable, in LaTeX. The standard errors are verimetrics' default (HC1):
    Lee's are clustered by state, district and decade, which the public data
    cannot reproduce. Imbens-Kalyanaraman's Table 1 lists estimators, not
    regressions, so etable has no version of it."""
    table = vm.etable(models, keep=list(ROW_TERM.values()), digits=3, stats=("nobs", "vcov"),
                      labels={term: row for row, term in ROW_TERM.items()})
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    (results / "table2.tex").write_text(
        table.to_latex(caption="Lee (2008), Table II: effect of winning an election on "
                               "subsequent party electoral success",
                       label="tab:lee2") + "\n", encoding="utf-8")


def label(procedure, h):
    """Row label; a bandwidth passed in from the paper is shown in it."""
    if h is None or procedure == "IK bandwidth, h_opt":
        return procedure
    return f"{procedure} (h = {h}, given)"


def ik_table(df):
    """Imbens-Kalyanaraman's Table 1: local linear RD, triangular kernel, EHW errors."""
    estimates = {}
    for procedure, h, _, _ in IK_PUBLISHED:
        if procedure == "IK bandwidth, h_opt":
            fit = vm.rdd(df, outcome=OUTCOME, running=RUNNING, cutoff=0.0,
                         bandwidth_select="ik", vcov="HC0")
            estimates[TABLE_1, procedure, 1] = (fit.bandwidth,)
        elif h is not None:
            # The other bandwidths come from selectors verimetrics does not
            # have; the printed bandwidth is passed in.
            fit = vm.rdd(df, outcome=OUTCOME, running=RUNNING, cutoff=0.0,
                         bandwidth=float(h), bandwidth_select="ik", vcov="HC0")
        else:
            # Global polynomial of the same order on each side, fitted
            # separately, with homoskedastic errors on each side.
            order = ["linear", "quadratic", "cubic", "quartic", "quintic"].index(
                procedure.split()[-1]) + 1
            terms = " + ".join(f"I(x**{k})" for k in range(1, order + 1))
            left, right = (vm.ols(f"{OUTCOME} ~ {terms}", data=df[side], vcov="iid")
                           for side in (df["x"] < 0, df["x"] >= 0))
            effect = right.coefficients["Intercept"] - left.coefficients["Intercept"]
            se = float(np.hypot(left.std_errors["Intercept"], right.std_errors["Intercept"]))
            estimates[TABLE_1, label(procedure, h), 2] = (effect, se)
            continue
        estimates[TABLE_1, label(procedure, h), 2] = (fit.effect, fit.se)
    return estimates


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
    with warnings.catch_warnings():
        # High-order polynomials in the margin are badly conditioned by design.
        warnings.filterwarnings("ignore", message="Design matrix is near-singular")
        estimates = {**lee_table(df), **ik_table(df)}
    published = {
        TABLE_II: {row: [(c,) if c else () for c in cells]
                   for row, cells in LEE_PUBLISHED.items()},
        TABLE_1: {"_headers": ["h", "Estimate (s.e.)"],
                  **{label(p, h): [(h,) if (h and p == "IK bandwidth, h_opt") else (),
                         (est, se)]
                     for p, h, est, se in IK_PUBLISHED}},
    }
    notes = [
        "Lee's Table II: least squares with a 4th-order polynomial in the margin, all "
        "terms interacted with victory; N = 6,558. Column (6) regresses the residual of "
        "next vote share on all covariates; (7) the change in vote share since t-1; "
        "(8) the vote share in t-1 (a placebo). Lee's standard errors are clustered by "
        "state, district and decade, which the public data cannot reproduce, so only "
        "estimates are compared.",
        "",
        "Imbens-Kalyanaraman's Table 1: local linear regression on each side with a "
        "triangular kernel and Eicker-Huber-White standard errors (`vcov=\"HC0\"`). Only "
        "the first bandwidth is computed by verimetrics (`bandwidth_select=\"ik\"`); the "
        "others come from selectors verimetrics does not have, so the printed bandwidth "
        "is passed in. Global polynomials are fitted separately on each side with "
        "homoskedastic errors. The uniform-kernel row is not reproduced."]
    write_results(published, estimates, notes)


if __name__ == "__main__":
    main()
