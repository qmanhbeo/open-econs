"""Checks against Stata output printed in the Stata manuals.

These reproduce worked examples from the Stata documentation on Stata's own
example datasets and compare with the numbers as printed, to the last printed
digit (half a unit in the last place).  The datasets are StataCorp's and are
not redistributed here: each test downloads its dataset from
www.stata-press.com and skips when it cannot.

- [XT] xtreg, examples 2 and 3 (Stata 19 manual): fixed effects on
  ``nlswork`` with two regressors omitted because of collinearity (``grade``,
  constant within person, and ``2.race``), with conventional and robust
  standard errors.  https://www.stata.com/manuals/xtxtreg.pdf
"""

from __future__ import annotations

import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import verimetrics as vm

pytestmark = pytest.mark.stata

STATA_PRESS = "https://www.stata-press.com/data/r19/"


def _download(name: str, cache: Path) -> pd.DataFrame:
    path = cache / f"{name}.dta"
    if not path.exists():
        try:
            req = urllib.request.Request(STATA_PRESS + f"{name}.dta",
                                         headers={"User-Agent": "Mozilla/5.0 (verimetrics tests)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                path.write_bytes(resp.read())
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            pytest.skip(f"cannot download {name}.dta from stata-press.com: {exc}")
    return pd.read_stata(path, convert_categoricals=False)


def _close_to_printed(value: float, printed: str) -> None:
    """``value`` rounds to the printed number (half a unit in the last place)."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    tol = 0.5 * 10.0 ** -decimals
    assert abs(value - float(printed)) <= tol * (1 + 1e-9), (value, printed)


@pytest.fixture(scope="module")
def nlswork(tmp_path_factory) -> pd.DataFrame:
    df = _download("nlswork", tmp_path_factory.mktemp("stata_press"))
    df["black"] = (df["race"] == 2).astype(float)
    df.loc[df["race"].isna(), "black"] = np.nan
    return df


XTREG_FORMULA = ("ln_wage ~ grade + age + I(age**2) + ttl_exp + I(ttl_exp**2) + tenure"
                 " + I(tenure**2) + black + not_smsa + south")
TERMS = ["age", "I(age ** 2)", "ttl_exp", "I(ttl_exp ** 2)", "tenure", "I(tenure ** 2)",
         "not_smsa", "south"]

# Printed in [XT] xtreg, example 2 (vce conventional) and example 3 (robust).
COEF = [".0359987", "-.000723", ".0334668", ".0002163", ".0357539", "-.0019701",
        "-.0890108", "-.0606309"]
SE_IID = [".0033864", ".0000533", ".0029653", ".0001277", ".0018487", ".000125",
          ".0095316", ".0109319"]
SE_ROBUST = [".0052407", ".0000845", ".004069", ".0001763", ".0024683", ".0001696",
             ".0137629", ".0163366"]


@pytest.mark.parametrize(("vcov", "se_printed"), [("iid", SE_IID), (None, SE_ROBUST)],
                         ids=["conventional", "robust"])
def test_xtreg_fe_manual_example(nlswork, vcov, se_printed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", vm.CollinearityWarning)
        warnings.simplefilter("ignore", vm.RowsDroppedWarning)
        m = vm.fe(XTREG_FORMULA, data=nlswork, entity="idcode", vcov=vcov)
    # "note: grade omitted because of collinearity." / "2.race omitted ..."
    assert m.omitted == ("grade", "black")
    assert m.nobs == 28091  # "Number of obs = 28,091"
    _close_to_printed(m.r_squared, ".1727")  # "R-squared: Within = 0.1727"
    terms = [t for t in m.coefficients.index if t not in ("Intercept",)]
    assert [t.replace(" ", "") for t in terms] == [t.replace(" ", "") for t in TERMS]
    for term, b, se in zip(terms, COEF, se_printed):
        _close_to_printed(m.coefficients[term], b)
        _close_to_printed(m.std_errors[term], se)
