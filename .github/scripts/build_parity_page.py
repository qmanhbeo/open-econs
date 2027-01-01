"""Build docs/parity.md from the Stata and R reference tests.

    python .github/scripts/build_parity_page.py          # rewrite the page
    python .github/scripts/build_parity_page.py --check  # fail if it is stale

The page cannot drift from the tests: the number of tests and the tolerances
are read from the test files themselves (tests are counted by pytest
collection, tolerances by parsing every ``rtol=`` / ``atol=`` / ``abs=`` /
``rel=`` / ``decimal=`` argument and every ``< tol`` comparison).  Only the
mapping from test file to estimator and reference command is written by hand,
in ``ROWS`` below, and ``tests/non_stata_nor_r/test_parity_page.py`` fails when
a reference test file is missing from it.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "parity.md"
STATA = "tests/stata/tests/"
R = "tests/r/tests/"
STATA_EXPECTED = ROOT / "tests" / "stata" / "fixtures" / "expected"


@dataclass
class Row:
    area: str
    estimator: str
    stata: str = ""  # Stata reference, "" when none
    stata_files: list[str] = field(default_factory=list)
    r: str = ""  # R reference, "" when none
    r_files: list[str] = field(default_factory=list)
    note: str = ""
    # A Stata fixture (.dta label) that has to be generated before the tests run.
    pending_stata: str = ""
    short: str = ""  # a name for the row in running text


ROWS: list[Row] = [
    # Linear models
    Row("Linear models", "`ols` (iid, robust, cluster, HAC)",
        "`regress`, `newey`", [STATA + "test_stata_ols.py"],
        note="The F statistic is compared at 1e-4."),
    Row("Linear models", "OLS diagnostics (White, Breusch-Godfrey, Cook's distance, DFBETAS, leverage, Ljung-Box)",
        "`estat imtest`, `estat bgodfrey`, `predict`, `wntestq`", [STATA + "test_stata_diagnostics.py"],
        "`lmtest`, `stats` (R 4.6.1)", [R + "test_r_diagnostics.py"],
        note="Cook's distance and DFBETAS are compared with Stata at 1e-4: Stata "
             "accumulates them in a different floating-point order (largest "
             "absolute gap about 4e-8)."),
    Row("Linear models", "`fe`, `PanelContext` (within, random effects, first differences, Hausman)",
        "`xtreg, fe` / `re`, `hausman`, `reghdfe`", [STATA + "test_stata_panel.py"],
        note="Two-way clustered standard errors (against `reghdfe`) are compared at 1e-4."),
    Row("Linear models", "`fe(vcov=\"HAC\")` (Driscoll-Kraay style)",
        r="manual `sandwich` computation", r_files=[R + "test_fe_hac.py"],
        note="Also checked against statsmodels `cov_nw_groupsum`."),
    Row("Linear models", "`iv` (2SLS, fixed-effects IV)",
        "`ivregress 2sls`, `xtivreg, fe`", [STATA + "test_stata_iv.py"],
        "`AER::ivreg` + `sandwich`", [R + "test_r_iv.py", R + "test_r_iv_formula.py", R + "test_r_iv_first_stage.py"]),
    Row("Linear models", "`gmm`",
        "`gmm` (Stata 17)", [STATA + "test_stata_gmm.py"],
        "`gmm` 1.9-1", [R + "test_r_gmm.py"],
        note="R's HAC standard errors are compared at 1e-3: R takes them from "
             "different residuals than its own coefficients, and verimetrics keeps "
             "one consistent weighting matrix."),
    Row("Linear models", "`abond` (Arellano-Bond)",
        "`xtabond2` 3.7.2", [STATA + "test_stata_abond.py"]),
    Row("Linear models", "`quantile_reg`",
        "`qreg`, `bsqreg`", [STATA + "test_stata_qreg.py"],
        "`quantreg::rq`", [R + "test_r_qreg.py"],
        note="Bootstrap standard errors use different random draws, so they are "
             "compared loosely (1e-2 plus 10 percent)."),
    Row("Linear models", "`robust_reg`",
        "`rreg`", [STATA + "test_stata_rreg.py"],
        "`MASS::rlm`", [R + "test_r_rreg.py"],
        note="The R scale and weights are compared at 1e-5."),
    Row("Linear models", "`nls`",
        r="`nls`", r_files=[R + "test_nls.py"],
        note="Coefficients at 1e-4 and standard errors at 1e-5 against R; also "
             "checked against `scipy.optimize.curve_fit`."),
    Row("Linear models", "`boottest` (wild cluster bootstrap)",
        "`boottest` (SSC)", [STATA + "test_stata_boottest.py"],
        "`fwildclusterboot` 0.14.3", [R + "test_r_wildboot.py"],
        pending_stata="boottest", short="the wild cluster bootstrap"),
    Row("Linear models", "Collinear regressors (which one is omitted)",
        "`regress`, `xtreg, fe`", [STATA + "test_stata_collinear.py"],
        pending_stata="collinear", short="collinear designs"),
    Row("Linear models", "`oaxaca` (Blinder-Oaxaca)",
        "`oaxaca` 4.1.1 (Jann)", [STATA + "test_stata_oaxaca.py"],
        note="Point estimates only; Stata's delta-method standard errors are not compared yet."),
    # Limited dependent variables
    Row("Limited dependent variables", "`logit`, `probit`",
        "`logit`, `probit`", [STATA + "test_stata_logit_probit.py"]),
    Row("Limited dependent variables", "`mlogit`",
        "`mlogit`", [STATA + "test_mlogit.py"],
        "`nnet::multinom`", [STATA + "test_mlogit.py"],
        note="R coefficients only, at 1e-3: `nnet` stops its optimiser earlier."),
    Row("Limited dependent variables", "`ologit`, `oprobit`",
        "`ologit`, `oprobit`", [STATA + "test_stata_ordered.py"],
        "`MASS::polr`", [R + "test_r_ordered.py"]),
    Row("Limited dependent variables", "`tobit`",
        "`tobit`", [STATA + "test_stata_tobit.py"],
        "`AER::tobit`", [R + "test_r_tobit.py"]),
    Row("Limited dependent variables", "`poisson` (PPML with fixed effects)",
        "`ppmlhdfe` 2.3.3", [STATA + "test_stata_poisson.py"],
        "`fixest::fepois`", [R + "test_r_poisson.py"]),
    Row("Limited dependent variables", "`nbreg`",
        "`nbreg`", [STATA + "test_stata_nbreg.py"],
        "`MASS::glm.nb`, `fixest::fenegbin`", [R + "test_r_nbreg.py"]),
    # Causal inference
    Row("Causal inference", "`did`, `event_study`",
        "`regress` with interactions", [STATA + "test_stata_did.py", STATA + "test_stata_event_study.py"],
        "`fixest::feols`", [R + "test_r_did_event_study.py"],
        note="Stata event-study p-values far in the tails are compared at 1e-4. The "
             "R DiD standard error is compared at 2e-2 because fixest uses another "
             "small-sample formula; the Stata test checks it at 1e-6."),
    Row("Causal inference", "`did_cs` (Callaway-Sant'Anna)",
        "`csdid`", [STATA + "test_stata_did_cs.py"],
        "`did::att_gt`, `did::aggte`", [R + "test_r_did_cs.py", R + "test_r_did_cs_aggte.py"]),
    Row("Causal inference", "`did_sa` (Sun-Abraham)",
        r="`fixest::sunab` 0.14.2", r_files=[R + "test_r_did_sa.py"]),
    Row("Causal inference", "`did_gardner` (two-stage DiD)",
        r="`did2s` 1.2.1", r_files=[R + "test_r_did_gardner.py"]),
    Row("Causal inference", "`rdd`",
        "`rdrobust`", [STATA + "test_stata_rdd.py"]),
    Row("Causal inference", "`density_test`",
        "`rddensity`", [STATA + "test_stata_rdd_density.py"]),
    Row("Causal inference", "`cem`",
        "`cem` (SSC)", [STATA + "test_cem.py", STATA + "test_stata_cem_autocuts.py"]),
    Row("Causal inference", "`balance`",
        "`ttest, unequal`; `pstest`-style weights", [STATA + "test_stata_balance.py", STATA + "test_stata_balance_weighted.py"],
        note="The `balance()` table rounds to 4 decimals, so it is compared at 1e-3; "
             "the p-values at 1e-12."),
    Row("Causal inference", "`rosenbaum_bounds`",
        "`rbounds` 1.1.6", [STATA + "test_stata_rosenbaum.py"]),
    Row("Causal inference", "`synth`, `placebo_space`, `placebo_time`",
        r="`Synth`", r_files=[R + "test_synth.py", R + "test_synth_placebo.py"],
        note="Donor weights and gap paths are compared with R at 1e-2: the weights "
             "solve a non-convex problem, and R and verimetrics stop at slightly "
             "different points."),
    # Time series
    Row("Time series", "`adf`, `pp`, `kpss`, `dfgls`, `zivot_andrews`",
        "`dfuller`, `pperron`", [STATA + "test_timeseries_adf_pp.py"],
        "`urca`", [R + "test_timeseries_urca.py"],
        note="`kpss` and `zivot_andrews` are checked against R only; one PP statistic at 2e-5."),
    Row("Time series", "`arima`, `arma`",
        "`arima`", [STATA + "test_timeseries_arima.py"],
        "`stats::arima`", [R + "test_timeseries_arima.py"],
        note="Log-likelihoods at 1e-6; coefficients at 1e-4 (numerical optimiser)."),
    Row("Time series", "`garch`",
        "`arch`", [STATA + "test_timeseries_garch.py"],
        "`rugarch`", [R + "test_timeseries_garch.py"],
        note="Compared at 6e-3: the likelihood is flat near the optimum."),
    Row("Time series", "`var_fit`, `var_select_order`",
        "`var`, `varsoc`", [STATA + "test_stata_var_lagorder.py"],
        "`vars::VARselect`", [R + "test_r_var_lagorder.py"]),
    Row("Time series", "`granger_causality`, `instantaneous_causality`",
        r="`vars::causality`", r_files=[R + "test_r_var_granger.py"],
        note="F statistics and p-values at 1e-4; a check that the Wald and F "
             "p-values agree uses 1e-2."),
    Row("Time series", "`johansen_cointegration`",
        "`vecrank`", [STATA + "test_stata_johansen.py"],
        "`urca::ca.jo`", [R + "test_r_johansen.py"],
        note="R is compared at 1e-4."),
    Row("Time series", "`vecm_fit`, `vec2var`",
        r="structure only", r_files=[R + "test_r_vecm.py"],
        note="No numerical VECM check yet: the R fixture stores no VECM estimates."),
    Row("Time series", "`ardl_fit`, `uecm_fit`, `bounds_test`",
        "`ardl` 1.0.6", [STATA + "test_stata_ardl.py"],
        "`ARDL` 0.2.5", [R + "test_r_ardl.py"]),
]

# Estimators with no Stata or R reference test yet, said plainly on the page.
NOT_CHECKED = [
    "`psm`: no Stata (`teffects psmatch`) or R (`MatchIt`) comparison yet.",
    "`ols` against R `lm` / `fixest` and `logit` / `probit` against R `glm`: "
    "only the Stata side is checked.",
    "`abond`, `rdd` and `density_test` against R: only the Stata side is checked.",
    "`did_cs(vcov=\"HAC\")`: a project convention with no Stata or R counterpart; "
    "it warns when used.",
    "`quantile_reg` analytic standard errors are checked for `vcov=\"iid\"` only, "
    "the one type it offers; `PanelContext.re` keeps classical standard errors by "
    "default until a robust default is checked against Stata.",
]

_KW = re.compile(r"^(r|a)?tol$|^abs$|^rel$|^decimal$|tol$", re.I)


def _module_constants(tree: ast.Module) -> dict[str, float]:
    out: dict[str, float] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                v = ast.literal_eval(node.value)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[node.targets[0].id] = float(v)
    return out


def _number(node: ast.expr, consts: dict[str, float]) -> float | None:
    try:
        v = ast.literal_eval(node)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    except (ValueError, SyntaxError, TypeError):
        pass
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    return None


def _marks(decorators: list[ast.expr]) -> set[str]:
    out = set()
    for d in decorators:
        for n in ast.walk(d):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) \
                    and n.value.attr == "mark":
                out.add(n.attr)
    return out


def _module_marks(tree: ast.Module) -> set[str]:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets):
            return _marks([node.value])
    return set()


def _reference_tests(tree: ast.Module, marker: str) -> list[ast.AST]:
    """The test functions (and their helpers' bodies are not followed) that
    carry ``marker``, directly, through their class or through the module."""
    module = marker in _module_marks(tree)
    out: list[ast.AST] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            cls = module or marker in _marks(node.decorator_list)
            out += [f for f in node.body if isinstance(f, ast.FunctionDef)
                    and f.name.startswith("test") and (cls or marker in _marks(f.decorator_list))]
        elif isinstance(node, ast.FunctionDef) and node.name.startswith("test") \
                and (module or marker in _marks(node.decorator_list)):
            out.append(node)
    return out


def tolerances(path: Path, marker: str) -> list[float]:
    """Every positive tolerance used by the ``marker`` tests of a file.

    Module-level helper functions that those tests call are included, since
    many files compare through a shared ``_check`` helper; negative checks
    (``!= approx(...)``) are not tolerances and are skipped.
    """
    tree = ast.parse(path.read_text())
    consts = _module_constants(tree)
    tests = _reference_tests(tree, marker)
    called = {n.func.id for t in tests for n in ast.walk(t)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name in called and not n.name.startswith("test")]
    negated = {id(c) for s in tests + helpers for n in ast.walk(s)
               if isinstance(n, ast.Compare) and any(isinstance(o, ast.NotEq) for o in n.ops)
               for c in ast.walk(n)}
    found: list[float] = []
    for node in (n for s in tests + helpers for n in ast.walk(s) if id(n) not in negated):
        if isinstance(node, ast.keyword) and node.arg and _KW.search(node.arg):
            v = _number(node.value, consts)
            if v is not None:
                found.append(1.5 * 10 ** -v if node.arg == "decimal" else v)
        elif (isinstance(node, ast.Compare) and len(node.ops) == 1
              and isinstance(node.ops[0], (ast.Lt, ast.LtE))):
            v = _number(node.comparators[0], consts)
            if v is not None and 0 < v < 1:
                found.append(v)
    return [t for t in found if t > 0]


def test_counts(marker: str, files: list[str]) -> dict[str, int]:
    """Number of collected tests with ``marker`` in each file."""
    if not files:
        return {}
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
         "-m", marker, *sorted(set(files))],
        cwd=ROOT, capture_output=True, text=True, check=False,
    ).stdout
    counts: dict[str, int] = {}
    for line in out.splitlines():
        if "::" in line:
            f = line.split("::", 1)[0]
            counts[f] = counts.get(f, 0) + 1
    return counts


def _fmt(t: float) -> str:
    m, e = f"{t:.0e}".split("e")
    return f"{m}e{int(e)}"


def _tol_cell(stata_files: list[str], r_files: list[str]) -> str:
    tols = [t for f in stata_files for t in tolerances(ROOT / f, "stata")]
    tols += [t for f in r_files for t in tolerances(ROOT / f, "r")]
    if not tols:
        return "exact"
    lo, hi = min(tols), max(tols)
    return _fmt(hi) if lo == hi else f"{_fmt(lo)} to {_fmt(hi)}"


def build() -> str:
    stata_counts = test_counts("stata", [f for r in ROWS for f in r.stata_files])
    r_counts = test_counts("r", [f for r in ROWS for f in r.r_files])
    n_stata = sum(stata_counts.values())
    n_r = sum(r_counts.values())
    pending = [r for r in ROWS if r.pending_stata and not (STATA_EXPECTED / f"{r.pending_stata}.dta").exists()]
    n_pending = sum(stata_counts.get(f, 0) for r in pending for f in r.stata_files)

    lines = [
        "# Parity with Stata and R",
        "",
        "verimetrics is checked against the output of Stata and R on every push.",
        "The reference numbers were produced by running the Stata and R commands",
        "below on the same data; they are committed to the repository, and the",
        "tests compare verimetrics with them in CI on Python 3.10 and 3.13 and",
        "on the oldest supported dependency versions.",
        "",
        f"**{n_stata - n_pending + n_r} reference tests run in CI:** "
        f"{n_stata - n_pending} against Stata and {n_r} against R.",
        "Most quantities are compared at an absolute or relative tolerance of",
        "1e-6 or tighter. Where a comparison is looser, the notes say which",
        "quantity and why.",
        "",
        "This page is generated from the tests by",
        "[`.github/scripts/build_parity_page.py`](../.github/scripts/build_parity_page.py),",
        "and a test fails when it is out of date, so the counts and tolerances",
        "below are the ones CI runs. *Tolerance* is the range of tolerances used",
        "in the test files for that row, including checks of secondary",
        "quantities.",
        "",
    ]
    if pending:
        names = " and ".join(r.short or r.estimator for r in pending)
        lines += [
            f"{n_pending} more Stata tests ({names}) are written but skip until",
            "their Stata output is generated, so they are not counted above.",
            "",
        ]
    area = None
    for row in ROWS:
        if row.area != area:
            area = row.area
            lines += [f"## {area}", "",
                      "| Estimator | Stata | R | Tests (Stata / R) | Tolerance | Notes |",
                      "| --- | --- | --- | --- | --- | --- |"]
        ns = sum(stata_counts.get(f, 0) for f in row.stata_files)
        nr = sum(r_counts.get(f, 0) for f in row.r_files)
        stata = row.stata or "none"
        note = row.note
        if row in pending:
            stata += " (waiting for a Stata run)"
        cells = [row.estimator, stata, row.r or "none",
                 f"{ns if row.stata else '-'} / {nr if row.r else '-'}",
                 _tol_cell(row.stata_files, row.r_files), note]
        lines.append("| " + " | ".join(cells) + " |")
        if row is ROWS[-1] or ROWS[ROWS.index(row) + 1].area != area:
            lines.append("")
    lines += ["## Not checked yet", ""]
    lines += [f"- {item}" for item in NOT_CHECKED]
    lines += [
        "",
        "## Check it yourself",
        "",
        "```bash",
        "git clone https://github.com/qmanhbeo/verimetrics",
        "cd verimetrics",
        "pip install -e \".[dev]\"",
        "pytest -m \"stata or r\"",
        "```",
        "",
        "The Stata `.do` files are in `tests/stata/generate-fixtures/` and the R",
        "scripts in `tests/r/generate-fixtures/`, so the reference numbers can be",
        "regenerated from scratch.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    text = build()
    if "--check" in sys.argv:
        if PAGE.read_text() != text:
            sys.exit("docs/parity.md is out of date; run .github/scripts/build_parity_page.py")
        print("docs/parity.md is up to date")
    else:
        PAGE.write_text(text)
        print(f"wrote {PAGE.relative_to(ROOT)}")
