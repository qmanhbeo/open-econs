"""vm.etable: side-by-side regression tables built from tidy()."""

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm


@pytest.fixture(scope="module")
def fits():
    rng = np.random.default_rng(5)
    n = 400
    df = pd.DataFrame({
        "educ": rng.normal(12, 2, n), "exper": rng.normal(10, 5, n),
        "firm": rng.integers(0, 40, n),
    })
    df["wage"] = 1 + 0.08 * df.educ + 0.02 * df.exper + rng.normal(0, 0.5, n)
    df["hi"] = (df.wage > df.wage.median()).astype(int)
    return (
        vm.ols("wage ~ educ", data=df),
        vm.fe("wage ~ educ + exper", data=df, entity="firm"),
        vm.logit("hi ~ educ + exper", data=df),
    )


def test_cells_match_tidy_and_stars(fits):
    t = vm.etable(list(fits), drop=["Intercept"], labels={"educ": "Schooling"})
    frame = t.to_frame()
    assert list(frame.columns) == ["(1)", "(2)", "(3)"]
    row = frame.index.get_loc("Schooling")
    tidy = fits[2].tidy().set_index("term")
    est, se, p = tidy.loc["educ", ["estimate", "std_error", "p_value"]]
    stars = "*" * sum(p < c for c in (0.1, 0.05, 0.01))
    assert frame.iloc[row, 2] == f"{est:.3f}{stars}"
    assert frame.iloc[row + 1, 2] == f"({se:.3f})"
    assert "Intercept" not in frame.index
    assert frame.loc["Fixed effects"].tolist() == ["", "firm", ""]
    assert frame.loc["Std. errors"].tolist() == ["HC1", "Clustered (firm)", "HC1"]
    assert frame.loc["Observations"].tolist() == ["400"] * 3
    # exper is not in model (1): blank cells, not zeros
    r_exper = frame.index.get_loc("exper")
    assert frame.iloc[r_exper, 0] == "" and frame.iloc[r_exper + 1, 0] == ""


def test_formats_and_options(fits):
    t = vm.etable({"OLS": fits[0], "Logit": fits[2]}, keep=["educ"], stars=(0.05, 0.01, 0.001), digits=2)
    s = str(t)
    assert "OLS" in s and "Logit" in s and "* p<0.05, ** p<0.01, *** p<0.001" in s
    assert t.terms == ["educ"]
    assert t.to_markdown().startswith("|  | OLS | Logit |")
    tex = t.to_latex(caption="Wages", label="tab:w")
    assert r"\begin{tabular}{lcc}" in tex and r"\label{tab:w}" in tex and "$R^2$" in tex
    assert "<table>" in t.to_html()
    with pytest.raises(vm.SpecificationError, match="names"):
        vm.etable(list(fits), names=["a"])
    with pytest.raises(vm.SpecificationError, match="unknown stat"):
        vm.etable(fits[0], stats=["aic2"])


def test_latex_has_no_bare_angle_brackets(fits):
    """The star note's "p<0.1" must not reach LaTeX as a bare "<".

    In LaTeX's default OT1 font encoding a text-mode "<" prints as an
    inverted exclamation mark, so the note read "* p¡0.1" in a compiled paper.
    """
    tex = vm.etable(list(fits)).to_latex()
    assert "<" not in tex and ">" not in tex
    assert r"* p\textless{}0.1, ** p\textless{}0.05, *** p\textless{}0.01" in tex


def test_latex_without_summary_rows_has_one_closing_rule(fits):
    """stats=() must not leave a \\midrule directly above \\bottomrule."""
    tex = vm.etable(list(fits), stats=()).to_latex()
    assert "\\midrule\n\\bottomrule" not in tex
    assert tex.count("\\midrule") == 1
