# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>2.2.0,<3", "pyreadr"]
# ///
"""Replicate the tobit estimates of Fair's affairs model in the censReg vignette.

Henningsen, A., "Estimating Censored Regression Models in R using the censReg
Package", the vignette of the R package censReg. It fits Fair's (1978) model of
the number of extramarital affairs in the past year (601 people, 451 of them
reporting none) as a tobit censored at zero, then again with the sign of the
outcome flipped and censoring from the right.

Run:  uv run replicate.py   (a few seconds)
It downloads the data (9 KB), fits the models, compares each number with the
printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import math
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import pyreadr

import verimetrics as vm

# Affairs as packaged in the R package AER (GPL-2/3). The vignette reads it
# from AER too. Printed values: inst/doc/censReg.pdf at commit
# 5eb6b525a6db0d33de846835b40c6dbd828f3d3a of the CRAN mirror of censReg (0.5-40).
DATA_URL = (
    "https://raw.githubusercontent.com/cran/AER/"
    "342a1842306047a279e47026c3800718221a3b2c/data/Affairs.rda"
)
DATA_SHA256 = "26174b45835bc21f04e6faf6a4b943b9003df260c7b442eaf3d361cd92f4a925"

TERMS = ["(Intercept)", "age", "yearsmarried", "religiousness", "occupation", "rating",
         "logSigma"]
RHS = "age + yearsmarried + religiousness + occupation + rating"

# summary(estResult): (estimate, standard error).
SUMMARY = "summary(estResult): tobit censored at zero"
SUMMARY_PRINTED = {
    "(Intercept)": ("8.17420", "2.74145"),
    "age": ("-0.17933", "0.07909"),
    "yearsmarried": ("0.55414", "0.13452"),
    "religiousness": ("-1.68622", "0.40375"),
    "occupation": ("0.32605", "0.25442"),
    "rating": ("-2.28497", "0.40783"),
    "logSigma": ("2.10986", "0.06710"),
}
SUMMARY_EXTRA = {"Log-likelihood": "-705.5762", "Left-censored": "451", "Uncensored": "150",
                 "Right-censored": "0"}
# cbind(coef(estResult), coef(estResultMinus)): the second model is
# -affairs, censored from the right at zero.
CBIND = "cbind(coef(estResult), coef(estResultMinus))"
CBIND_PRINTED = {
    "(Intercept)": ("8.1741974", "-8.1741974"),
    "age": ("-0.1793326", "0.1793326"),
    "yearsmarried": ("0.5541418", "-0.5541418"),
    "religiousness": ("-1.6862205", "1.6862205"),
    "occupation": ("0.3260532", "-0.3260532"),
    "rating": ("-2.2849727", "2.2849727"),
    "logSigma": ("2.1098592", "2.1098592"),
}
# Not reproduced: the random-effects panel tobit of Section 3 (simulated
# data, and vm.tobit() has no panel model).


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_data():
    raw = download(DATA_URL, DATA_SHA256)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Affairs.rda"
        path.write_bytes(raw)
        return pyreadr.read_r(str(path))["Affairs"]


def check(value, printed):
    """Compare at the precision the vignette printed."""
    target = Decimal(printed)
    rounded = Decimal(repr(float(value))).quantize(
        Decimal(1).scaleb(target.as_tuple().exponent), rounding=ROUND_HALF_UP)
    return "match" if rounded == target else "DIFFERENT"


def estimates(fit):
    """Coefficients and standard errors in censReg's order, log(sigma) last.

    The standard error of log(sigma) is se(sigma) / sigma (delta method).
    """
    coef = {("(Intercept)" if n == "Intercept" else n): v for n, v in fit.coefficients.items()}
    se = {("(Intercept)" if n == "Intercept" else n): v for n, v in fit.std_errors.items()}
    var_sigma = fit.vcov(full=True).loc["sigma", "sigma"]
    coef["logSigma"] = fit.log_scale
    se["logSigma"] = math.sqrt(var_sigma) / fit.sigma
    return coef, se


def main():
    df = load_data()
    df["minus_affairs"] = -df["affairs"]
    est = vm.tobit(f"affairs ~ {RHS}", df, left=0, vcov="iid")
    minus = vm.tobit(f"minus_affairs ~ {RHS}", df, left=None, right=0, vcov="iid")
    coef, se = estimates(est)
    coef_minus, _ = estimates(minus)

    rows, lines = [], []

    def record(table, row, stat, printed, value):
        status = check(value, printed)
        rows.append({"table": table, "row": row, "statistic": stat, "published": printed,
                     "verimetrics": f"{value:.7f}", "status": status})
        places = len(printed.partition(".")[2])
        return f"**{value:.{places}f}**" + ("" if status == "match" else " ✗") + f"<br>{printed}"

    lines += [f"## {SUMMARY}", "", "| | Estimate | Std. error |", "|---|---|---|"]
    for name, (p_est, p_se) in SUMMARY_PRINTED.items():
        lines.append(f"| {name} | {record(SUMMARY, name, 'estimate', p_est, coef[name])} | "
                     f"{record(SUMMARY, name, 'standard error', p_se, se[name])} |")
    extra = {"Log-likelihood": est.llf, "Left-censored": est.n_left,
             "Uncensored": est.nobs - est.n_left - est.n_right,
             "Right-censored": est.n_right}
    for name, printed in SUMMARY_EXTRA.items():
        lines.append(f"| {name} | {record(SUMMARY, name, 'value', printed, extra[name])} | |")

    lines += ["", f"## {CBIND}", "", "| | estResult | estResultMinus |", "|---|---|---|"]
    for name, (p1, p2) in CBIND_PRINTED.items():
        lines.append(f"| {name} | {record(CBIND, name, 'estResult', p1, coef[name])} | "
                     f"{record(CBIND, name, 'estResultMinus', p2, coef_minus[name])} |")
    lines.append("")

    comparison = pd.DataFrame(rows)
    n_match = int((comparison["status"] == "match").sum())
    top = [f"{len(comparison)} published numbers checked: **{n_match} match** at the printed "
           f"precision, {len(comparison) - n_match} differ (marked ✗).", "",
           "Each cell is **verimetrics** above the published value.", ""]
    notes = ["Model-based (OIM) standard errors. censReg estimates log(sigma); verimetrics "
             "reports sigma, so the script prints `log_scale` and its standard error "
             "se(sigma)/sigma.",
             "",
             "Not reproduced: the random-effects panel tobit of Section 3, which "
             "`vm.tobit()` does not offer."]
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    comparison.to_csv(results / "comparison.csv", index=False)
    (results / "tables.md").write_text("\n".join([*top, *lines, *notes]) + "\n", encoding="utf-8")
    manuscript_table(est, minus, results)
    print(top[0].replace("**", ""))
    print(f"Saved to {results}")


def manuscript_table(est, minus, results):
    """The two tobit fits as a reader would put them in a paper, built with
    vm.etable, in LaTeX. etable shows what tidy() lists, the regressors, so
    sigma (or log sigma) has no row in this file."""
    table = vm.etable({"Affairs, left-censored": est, "Minus affairs, right-censored": minus},
                      digits=3, stats=("nobs", "ll", "vcov"),
                      labels={"Intercept": "(Intercept)"})
    (results / "tobit.tex").write_text(
        table.to_latex(caption="Tobit models of the number of extramarital affairs",
                       label="tab:affairs") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
