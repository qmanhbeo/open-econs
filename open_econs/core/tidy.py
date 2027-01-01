"""Shared column vocabulary for ``tidy()`` tables.

Every coefficient or effect table returned by ``tidy()`` (and by
``margins()``, ``irr()`` and ``odds_ratios()``) uses the same seven
machine-readable columns, in this order::

    term, estimate, std_error, statistic, p_value, conf_low, conf_high

Extra identifying columns (for example ``outcome`` in a multinomial logit)
come first.  ``summary()`` still prints the familiar Stata labels through
:func:`stata_table`, so the terminal output is unchanged.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

TIDY_COLUMNS: tuple[str, ...] = (
    "term",
    "estimate",
    "std_error",
    "statistic",
    "p_value",
    "conf_low",
    "conf_high",
)


def stata_table(
    df: pd.DataFrame,
    stat: Literal["t", "z"] = "t",
    *,
    estimate: str = "Coef",
) -> pd.DataFrame:
    """Rename a tidy table's columns to Stata's labels for ``summary()``.

    ``stat`` picks ``t``/``P>|t|`` or ``z``/``P>|z|``.  ``estimate`` sets the
    label of the point estimate (``Coef``, ``dy/dx``, ``IRR`` ...).
    """
    labels = {
        "outcome": "Outcome",
        "term": "Variable",
        "estimate": estimate,
        "std_error": "Std Err",
        "statistic": stat,
        "p_value": f"P>|{stat}|",
        "conf_low": "0.025",
        "conf_high": "0.975",
    }
    return df.rename(columns=labels)
