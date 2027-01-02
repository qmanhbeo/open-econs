# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>=2.0.2,<3", "pyreadr"]
# ///
"""Replicate the regression columns of Table 3 in Dehejia & Wahba (1999).

"Causal Effects in Nonexperimental Studies: Reevaluating the Evaluation of
Training Programs", Journal of the American Statistical Association 94(448).

A randomized trial showed that a job-training programme raised earnings by about
$1,800. Would you find that without the trial, comparing trainees with people
from ordinary surveys? These are the regressions the paper starts from.

Run:  uv run replicate.py
It downloads the data, runs the regressions, compares each number with the
printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import io
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd
import pyreadr

import verimetrics as vm

MIXTAPE = ("https://raw.githubusercontent.com/scunning1975/mixtape/"
           "ca4279a87a6f0759f6b6f02841a53bdd68e27d3c/")
ECDAT = ("https://raw.githubusercontent.com/cran/Ecdat/"
         "e2ae1b8c2a4f5b08446a965c7f7b98568162bb32/data/")
NSW = (MIXTAPE + "nsw_mixtape.dta", "fc424cfc9d7861f4b95a6612f27c7e842671fea5a8612edcfe0273ee62e6f0a4")
CPS = (MIXTAPE + "cps_mixtape.dta", "5cabe0546065d829f930c835526d2fc899df536ad49962eaf280cdf47177683f")
PSID = (ECDAT + "Treatment.rda", "767359c0be9da8211b4c9fa7a7a377e473a7a553e249fdaf4d422b92a0d17ea6")

TABLE = "Table 3: estimated effect of training on 1978 earnings ($)"
# Printed in the paper: (estimate, standard error), unadjusted then adjusted.
PUBLISHED = {
    TABLE: {
        "NSW (the randomized trial)": [("1,794", "633"), ("1,672", "638")],
        "PSID-1 comparison group": [("-15,205", "1,154"), ("731", "886")],
        "CPS-1 comparison group": [("-8,498", "712"), ("972", "550")],
    },
}
ADJUSTED = "re78 ~ treat + age + I(age**2) + educ + nodegree + black + hisp + re74 + re75"
# The table note lists the variables above. They reproduce the trial's row, but
# both survey rows only come out with 1975 earnings squared as well (see README).
EXTRA = " + I(re75**2)"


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
    nsw, cps = (pd.read_stata(io.BytesIO(download(*source))) for source in (NSW, CPS))
    psid = read_rda(download(*PSID), "Treatment")  # the 185 trainees and PSID-1
    psid = psid.assign(
        treat=psid["treat"].astype(int),
        black=(psid["ethn"] == "black").astype(int),
        hisp=(psid["ethn"] == "hispanic").astype(int),
        nodegree=(psid["educ"] < 12).astype(int),
    )
    return {
        "NSW (the randomized trial)": nsw,
        "PSID-1 comparison group": psid,
        "CPS-1 comparison group": pd.concat([nsw[nsw["treat"] == 1], cps]),
    }


def estimate(samples):
    out, fits = {}, {}
    for row, df in samples.items():
        adjusted = ADJUSTED if row.startswith("NSW") else ADJUSTED + EXTRA
        for col, formula in enumerate(("re78 ~ treat", adjusted), start=1):
            fit = vm.ols(formula, data=df, vcov="iid")
            out[TABLE, row, col] = (fit.coefficients["treat"], fit.std_errors["treat"])
            fits[f"{row.split(' ')[0]}, {'unadjusted' if col == 1 else 'adjusted'}"] = fit
    return out, fits


def manuscript_table(fits):
    """The regression columns of Table 3 as a reader would put them in a paper,
    built with vm.etable, in LaTeX: one column per sample and specification."""
    table = vm.etable(fits, keep=["treat"], labels={"treat": "Training"}, digits=0,
                      stats=("nobs",))
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    (results / "table3.tex").write_text(
        table.to_latex(caption="Table 3, estimated effect of training on 1978 earnings (dollars)",
                       label="tab:dw3") + "\n", encoding="utf-8")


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
    notes = ["Columns: (1) difference in means; (2) regression on age, age squared, education, no "
             "degree, black, Hispanic, and 1974 and 1975 earnings; for PSID-1 and CPS-1 also 1975 "
             "earnings squared, which the paper's note does not list (see the README)."]
    estimates, fits = estimate(load_data())
    write_results(PUBLISHED, estimates, notes)
    manuscript_table(fits)


if __name__ == "__main__":
    main()
