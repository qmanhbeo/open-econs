# /// script
# requires-python = ">=3.10"
# dependencies = ["verimetrics>2.2.0,<3", "pyreadr"]
# ///
"""Replicate the worked example of Callaway & Sant'Anna (2021) in their R package.

"Difference-in-Differences with Multiple Time Periods", Journal of Econometrics
225(2). The R package `did` documents the estimator on `mpdta`: log teen
employment in 500 US counties, 2003-2007, where states raised the minimum wage
in 2004, 2006 or 2007 (a subset of the paper's data). Its README prints the
group-time ATTs and the event-study and group aggregations; this script
estimates them with verimetrics and compares.

Run:  uv run replicate.py   (a few seconds)
It downloads the data (28 KB), runs the estimator, compares each number with
the printed one, and writes results/tables.md and results/comparison.csv.
"""
import hashlib
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import pyreadr

import verimetrics as vm

# mpdta, as packaged in the R package did (GPL-2), at a pinned commit whose
# README holds the printed output below.
COMMIT = "9ead26b9d37c7f2bc202bebc4f5e8220ab7e8c13"
DATA_URL = f"https://raw.githubusercontent.com/bcallaway11/did/{COMMIT}/data/mpdta.rda"
DATA_SHA256 = "0be3bc5eaaedaa50e047deaf45ad0e193e7210df1644103c63a6c1baa75965d4"

# README, "A short example": att_gt(yname = "lemp", tname = "year",
# idname = "countyreal", gname = "first.treat", xformla = ~1, data = mpdta,
# est_method = "reg"), never-treated controls. (estimate, bootstrap s.e.)
GROUP_TIME = "Group-time average treatment effects, summary(out)"
GROUP_TIME_PRINTED = {
    (2004, 2004): ("-0.0105", "0.0246"),
    (2004, 2005): ("-0.0704", "0.0332"),
    (2004, 2006): ("-0.1373", "0.0397"),
    (2004, 2007): ("-0.1008", "0.0357"),
    (2006, 2006): ("-0.0046", "0.0179"),
    (2006, 2007): ("-0.0412", "0.0192"),
    (2007, 2007): ("-0.0261", "0.0170"),
}
DYNAMIC = "Event study, aggte(out, type = \"dynamic\")"
DYNAMIC_PRINTED = {
    "overall": ("-0.0772", "0.0219"),
    0: ("-0.0199", "0.0123"),
    1: ("-0.0510", "0.0167"),
    2: ("-0.1373", "0.0413"),
    3: ("-0.1008", "0.0351"),
}
GROUP = "Group effects, aggte(out, type = \"group\")"
GROUP_PRINTED = {
    "overall": ("-0.031", "0.0126"),
    2004: ("-0.0797", "0.0291"),
    2006: ("-0.0229", "0.0176"),
    2007: ("-0.0261", "0.0175"),
}
# Not reproduced: the pre-treatment cells (e.g. 2006 in 2004) and the negative
# event times, which vm.did_cs() does not report, and the pre-test p-value.


def download(url, sha256):
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{url} is not the file this script expects.")
    return raw


def load_data():
    raw = download(DATA_URL, DATA_SHA256)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mpdta.rda"
        path.write_bytes(raw)
        return pyreadr.read_r(str(path))["mpdta"]


def check(value, printed):
    """Compare at the precision the README printed."""
    target = Decimal(printed)
    rounded = Decimal(repr(float(value))).quantize(
        Decimal(1).scaleb(target.as_tuple().exponent), rounding=ROUND_HALF_UP)
    return "match" if rounded == target else "DIFFERENT"


def main():
    df = load_data()
    out = vm.did_cs(df, outcome="lemp", entity="countyreal", time="year",
                    cohort="first.treat", method="reg", control_cohorts="never_treated")
    gt = out.att_group_time.set_index(["cohort", "time"])
    dyn = out.aggte(type="dynamic")
    grp = out.aggte(type="group")
    dyn_by = dyn.att_by.set_index("lead")
    grp_by = grp.att_by.set_index("cohort")

    ours = {GROUP_TIME: {}, DYNAMIC: {}, GROUP: {}}
    for (g, t) in GROUP_TIME_PRINTED:
        ours[GROUP_TIME][(g, t)] = (gt.loc[(g, t), "att"], gt.loc[(g, t), "se"])
    ours[DYNAMIC]["overall"] = (dyn.att, dyn.se)
    for e in (0, 1, 2, 3):
        ours[DYNAMIC][e] = (dyn_by.loc[e, "att"], dyn_by.loc[e, "se"])
    ours[GROUP]["overall"] = (grp.att, grp.se)
    for g in (2004, 2006, 2007):
        ours[GROUP][g] = (grp_by.loc[g, "att"], grp_by.loc[g, "se"])

    printed = {GROUP_TIME: GROUP_TIME_PRINTED, DYNAMIC: DYNAMIC_PRINTED, GROUP: GROUP_PRINTED}
    labels = {GROUP_TIME: lambda k: f"cohort {k[0]}, year {k[1]}",
              DYNAMIC: lambda k: "overall" if k == "overall" else f"event time {k}",
              GROUP: lambda k: "overall" if k == "overall" else f"cohort {k}"}
    rows, lines = [], []
    for table, body in printed.items():
        lines += [f"## {table}", "",
                  "| | ATT | Standard error (not compared) |", "|---|---|---|"]
        for key, (p_att, p_se) in body.items():
            att, se = ours[table][key]
            status = check(att, p_att)
            rows.append({"table": table, "row": labels[table](key), "statistic": "estimate",
                         "published": p_att, "verimetrics": f"{att:.6f}", "status": status})
            rows.append({"table": table, "row": labels[table](key),
                         "statistic": "standard error", "published": p_se,
                         "verimetrics": f"{se:.6f}", "status": "not compared"})
            places = len(p_att.partition(".")[2])
            mark = "" if status == "match" else " ✗"
            lines.append(f"| {labels[table](key)} | **{att:.{places}f}**{mark}<br>{p_att} "
                         f"| **{se:.4f}**<br>{p_se} |")
        lines.append("")

    comparison = pd.DataFrame(rows)
    est = comparison[comparison["statistic"] == "estimate"]
    n_match = int((est["status"] == "match").sum())
    top = [f"{len(est)} published numbers checked: **{n_match} match** at the printed "
           f"precision, {len(est) - n_match} differ (marked ✗).", "",
           "Each cell is **verimetrics** above the published value. The README's standard "
           "errors come from R's multiplier bootstrap (random, 999 draws), so they are "
           "shown beside verimetrics' analytic standard errors but not compared.", ""]
    notes = ["Not reproduced: the README's pre-treatment cells and negative event times, "
             "which `vm.did_cs()` does not report, and its pre-test p-value."]
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    comparison.to_csv(results / "comparison.csv", index=False)
    (results / "tables.md").write_text("\n".join([*top, *lines, *notes]) + "\n", encoding="utf-8")
    manuscript_tables(out, dyn, grp, results)
    print(top[0].replace("**", ""))
    print(f"Saved to {results}")


def manuscript_tables(out, dyn, grp, results):
    """The README's results as a reader would put them in a paper, built with
    vm.etable, in LaTeX: the group-time ATTs in one table, and the event-study
    and group aggregations side by side in another. etable shows the
    coefficients of each result, so the overall effects (a number per
    aggregation, not a coefficient) are not in these files."""
    labels = {f"g={g},t={t}": f"Cohort {g}, year {t}" for (g, t) in GROUP_TIME_PRINTED}
    labels.update({f"e={e}": f"Event time {e}" for e in range(4)})
    labels.update({f"g={g}": f"Cohort {g}" for g in (2004, 2006, 2007)})
    att = vm.etable({"ATT(g,t)": out}, labels=labels, digits=4, stats=())
    (results / "att_gt.tex").write_text(
        att.to_latex(caption="Group-time average treatment effects on log teen employment",
                     label="tab:cs_attgt") + "\n", encoding="utf-8")
    agg = vm.etable({"Event study": dyn, "Group effects": grp}, labels=labels, digits=4,
                    stats=())
    (results / "aggregations.tex").write_text(
        agg.to_latex(caption="Aggregated effects of the minimum wage on log teen employment",
                     label="tab:cs_agg") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
