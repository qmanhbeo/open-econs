# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>2.2.0,<3", "pyreadr"]
# ///
"""Replicate the ordered logit examples of Christensen (2019) on the wine data.

"Cumulative Link Models for Ordinal Regression with the R Package ordinal",
the article that ships with the R package ordinal. Its running example is
Randall's (1989) wine experiment: nine judges rated the bitterness of wine
from 1 to 5 under two temperatures and two skin-contact settings, 72 ratings.

Run:  uv run replicate.py   (a few seconds)
It downloads the data (1 KB) and the article's package commit, fits the models,
compares each number with the printed one, and writes results/tables.md and
results/comparison.csv.
"""
import hashlib
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyreadr

import verimetrics as vm

# The wine data as packaged in the R package ordinal (GPL-2/3), at the commit
# whose inst/doc/clm_article.pdf holds the printed output below.
COMMIT = "1a2775c6622ce0fa3ef695cffbb6776d6f7a6501"
DATA_URL = f"https://raw.githubusercontent.com/cran/ordinal/{COMMIT}/data/wine.rda"
DATA_SHA256 = "ff9ce2c15efebd289aa4e3ff1baf0a881bc80e796b96cd6752920fce4bc40a98"

# summary(fm1), fm1 <- clm(rating ~ temp + contact, data = wine):
# (estimate, standard error).
FM1 = "summary(fm1): rating ~ temp + contact, logit link"
FM1_PRINTED = {
    "tempwarm": ("2.5031", "0.5287"),
    "contactyes": ("1.5278", "0.4766"),
    "1|2": ("-1.3444", "0.5171"),
    "2|3": ("1.2508", "0.4379"),
    "3|4": ("3.4669", "0.5978"),
    "4|5": ("5.0064", "0.7309"),
}
# Model fit and tests printed in Section 4.1.
FIT = "Fit statistics and tests, Section 4.1"
FIT_PRINTED = {
    "fm1 log-likelihood": "-86.492",
    "fm1 AIC": "184.98",
    "fm2 (temp only) log-likelihood": "-92.013",
    "fm2 AIC": "194.03",
    "contact-only model AIC": "209.91",
    "fm0 (thresholds only) AIC": "215.44",
    "anova(fm2, fm1) LR statistic": "11.043",
    "drop1: LR statistic for temp": "26.928",
    "add1: LR statistic for temp": "23.4113",
    "add1: LR statistic for contact": "7.5263",
    "Type III Wald chi-square, temp": "22.417",
    "Type III Wald chi-square, contact": "10.275",
}
# Not reproduced: partial proportional odds (nominal = ~contact), scale effects
# (scale = ~temp), flexible and cloglog links, profile-likelihood confidence
# intervals and the soup examples; vm.ologit() has none of these.


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_data():
    raw = download(DATA_URL, DATA_SHA256)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "wine.rda"
        path.write_bytes(raw)
        d = pyreadr.read_r(str(path))["wine"]
    return pd.DataFrame({
        "rating": d["rating"].astype(int),
        "tempwarm": (d["temp"] == "warm").astype(int),
        "contactyes": (d["contact"] == "yes").astype(int),
    })


def check(value, printed):
    """Compare at the precision the article printed."""
    target = Decimal(printed)
    rounded = Decimal(repr(float(value))).quantize(
        Decimal(1).scaleb(target.as_tuple().exponent), rounding=ROUND_HALF_UP)
    return "match" if rounded == target else "DIFFERENT"


def aic(fit):
    k = len(fit.coefficients) + len(fit.cutpoints)
    return -2 * fit.llf + 2 * k


def main():
    df = load_data()
    fm1 = vm.ologit("rating ~ tempwarm + contactyes", df, vcov="iid")
    fm2 = vm.ologit("rating ~ tempwarm", df, vcov="iid")
    fm_c = vm.ologit("rating ~ contactyes", df, vcov="iid")
    fm0 = vm.ologit("rating ~ 1", df, vcov="iid")

    # Cutpoint standard errors come from the full covariance matrix.
    se_all = np.sqrt(np.diag(fm1.vcov().to_numpy()))
    names = list(fm1.coefficients.index) + list(fm1.cutpoints.index)
    se = dict(zip(names, se_all))
    est = {**fm1.coefficients.to_dict(), **fm1.cutpoints.to_dict()}
    key = {"tempwarm": "tempwarm", "contactyes": "contactyes",
           "1|2": "cut1", "2|3": "cut2", "3|4": "cut3", "4|5": "cut4"}

    fit_values = {
        "fm1 log-likelihood": fm1.llf,
        "fm1 AIC": aic(fm1),
        "fm2 (temp only) log-likelihood": fm2.llf,
        "fm2 AIC": aic(fm2),
        "contact-only model AIC": aic(fm_c),
        "fm0 (thresholds only) AIC": aic(fm0),
        "anova(fm2, fm1) LR statistic": 2 * (fm1.llf - fm2.llf),
        "drop1: LR statistic for temp": 2 * (fm1.llf - fm_c.llf),
        "add1: LR statistic for temp": 2 * (fm2.llf - fm0.llf),
        "add1: LR statistic for contact": 2 * (fm_c.llf - fm0.llf),
        "Type III Wald chi-square, temp": fm1.z_stats["tempwarm"] ** 2,
        "Type III Wald chi-square, contact": fm1.z_stats["contactyes"] ** 2,
    }

    rows, lines = [], []
    lines += [f"## {FM1}", "", "| | Estimate | Std. Error |", "|---|---|---|"]
    for name, (p_est, p_se) in FM1_PRINTED.items():
        cells = []
        for stat, printed, value in (("estimate", p_est, est[key[name]]),
                                     ("standard error", p_se, se[key[name]])):
            status = check(value, printed)
            rows.append({"table": FM1, "row": name, "statistic": stat, "published": printed,
                         "verimetrics": f"{value:.6f}", "status": status})
            places = len(printed.partition(".")[2])
            mark = "" if status == "match" else " ✗"
            cells.append(f"**{value:.{places}f}**{mark}<br>{printed}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"## {FIT}", "", "| | Value |", "|---|---|"]
    for name, printed in FIT_PRINTED.items():
        value = fit_values[name]
        status = check(value, printed)
        rows.append({"table": FIT, "row": name, "statistic": "value", "published": printed,
                     "verimetrics": f"{value:.6f}", "status": status})
        places = len(printed.partition(".")[2])
        mark = "" if status == "match" else " ✗"
        lines.append(f"| {name} | **{value:.{places}f}**{mark}<br>{printed} |")
    lines.append("")

    comparison = pd.DataFrame(rows)
    n_match = int((comparison["status"] == "match").sum())
    top = [f"{len(comparison)} published numbers checked: **{n_match} match** at the printed "
           f"precision, {len(comparison) - n_match} differ (marked ✗).", "",
           "Each cell is **verimetrics** above the published value.", ""]
    notes = ["Thresholds are verimetrics' cutpoints (same sign as `clm`'s), with standard "
             "errors from `vcov()`. AIC counts slopes and cutpoints. The likelihood-ratio "
             "statistics are twice the difference in log-likelihoods, and the Wald "
             "chi-squares are squared z statistics, as `anova`, `drop1` and `add1` compute "
             "them for one-parameter terms.",
             "",
             "Not reproduced: partial proportional odds, scale effects, the flexible and "
             "complementary log-log links, profile-likelihood intervals and the soup "
             "examples, which `vm.ologit()` does not offer."]
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    comparison.to_csv(results / "comparison.csv", index=False)
    (results / "tables.md").write_text("\n".join([*top, *lines, *notes]) + "\n", encoding="utf-8")
    manuscript_table(fm1, fm2, results)
    print(top[0].replace("**", ""))
    print(f"Saved to {results}")


def manuscript_table(fm1, fm2, results):
    """The cumulative link models as a reader would put them in a paper, built
    with vm.etable, in LaTeX. etable takes the slopes from tidy(), which does
    not list the thresholds, so the thresholds are not in this file."""
    table = vm.etable({"fm1": fm1, "fm2": fm2}, digits=3, stats=("nobs", "ll", "vcov"),
                      labels={"tempwarm": "Temperature: warm", "contactyes": "Contact: yes"})
    (results / "clm.tex").write_text(
        table.to_latex(caption="Cumulative link models for the bitterness of wine",
                       label="tab:wine") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
