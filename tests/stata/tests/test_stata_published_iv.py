"""The fixed-effects example printed in [XT] xtivreg (Stata 19 manual).

``xtivreg ln_w age c.age#c.age not_smsa (tenure = union south), fe`` on
``nlswork``.  The panel has people observed once ("Obs per group: min = 1"),
so N and the residual degrees of freedom show that Stata keeps them.  The data
is downloaded at test time; see ``test_stata_published.py``.
https://www.stata.com/manuals/xtxtivreg.pdf
"""

from __future__ import annotations

import warnings

import pytest

import verimetrics as vm

from .test_stata_published import _close_to_printed, _download

pytestmark = pytest.mark.stata

PRINTED = {  # coefficient, standard error
    "tenure": (".2403531", ".0373419"),
    "age": (".0118437", ".0090032"),
    "I(age ** 2)": ("-.0012145", ".0001968"),
    "not_smsa": ("-.0167178", ".0339236"),
}


def test_xtivreg_fe_manual_example(tmp_path):
    nlswork = _download("nlswork", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", vm.RowsDroppedWarning)
        r = vm.iv("ln_wage ~ age + I(age**2) + not_smsa | tenure ~ union + south",
                  data=nlswork, entity="idcode", vcov="iid")
    assert r.nobs == 19007  # "Number of obs = 19,007"
    assert r.df_resid == 14869  # "F(4133,14869)"
    _close_to_printed(r.rsd, ".63029359")  # sigma_e
    assert set(r.coefficients.index) == set(PRINTED)
    for term, (b, se) in PRINTED.items():
        _close_to_printed(r.coefficients[term], b)
        _close_to_printed(r.std_errors[term], se)
