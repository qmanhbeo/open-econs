"""Side-by-side regression tables for papers (``vm.etable``).

One column per model, coefficients with significance stars and standard
errors underneath, then the number of observations, R-squared and the
standard-error type.  The layout follows the usual economics journal style
(Stata ``esttab``, R ``fixest::etable`` / ``modelsummary``): stars at the
10/5/1 percent levels by default, standard errors in parentheses.

The table is built from each result's ``tidy()`` output, so every estimator
with a coefficient table can appear in it, and the numbers are the same ones
``tidy()`` reports.
"""

from __future__ import annotations

import html as _html
import math
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from verimetrics.errors import SpecificationError

_STAT_LABELS = {
    "nobs": "Observations",
    "r2": "R²",
    "adj_r2": "Adj. R²",
    "r2_within": "Within R²",
    "pseudo_r2": "Pseudo R²",
    "ll": "Log-likelihood",
    "fe": "Fixed effects",
    "vcov": "Std. errors",
}
_LATEX_STAT_LABELS = {"r2": "$R^2$", "adj_r2": "Adj. $R^2$", "pseudo_r2": "Pseudo $R^2$",
                      "r2_within": "Within $R^2$"}


def _stat_value(result: Any, key: str) -> Any:
    if key == "nobs":
        return getattr(result, "nobs", None)
    if key == "r2":
        return getattr(result, "r_squared", None)
    if key == "adj_r2":
        return getattr(result, "adj_r_squared", None)
    if key == "r2_within":
        return getattr(result, "r_squared_within", None)
    if key == "pseudo_r2":
        return getattr(result, "pseudo_r2", None)
    if key == "ll":
        return getattr(result, "llf", None)
    if key == "fe":
        call = vars(result).get("call") or {}
        fes = call.get("fixed_effects") or [
            c for c in (call.get("entity"), call.get("time")) if isinstance(c, str)
        ]
        if isinstance(fes, str):
            fes = [fes]
        return ", ".join(str(f) for f in fes) if fes else None
    if key == "vcov":
        token = getattr(result, "vcov_type", "") or ""
        if token == "cluster":
            cl = (vars(result).get("call") or {}).get("cluster")
            if isinstance(cl, (list, tuple)):
                cl = ", ".join(str(c) for c in cl)
            return f"Clustered ({cl})" if cl else "Clustered"
        return {"iid": "IID", "robust": "Robust", "HAC": "HAC"}.get(token, token) or None
    raise SpecificationError(
        f"etable(): unknown stat {key!r}; choose from {sorted(_STAT_LABELS)}."
    )


def _finite(v: Any) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


class RegressionTable:
    """A formatted regression table.  ``str(table)`` gives plain text; use
    :meth:`to_frame`, :meth:`to_markdown`, :meth:`to_latex` or
    :meth:`to_html` for other formats."""

    def __init__(
        self,
        *,
        names: list[str],
        terms: list[str],
        labels: Mapping[str, str],
        cells: dict[tuple[str, int], tuple[str, str]],
        stat_rows: list[tuple[str, list[str]]],
        note: str,
    ) -> None:
        self.names = names
        self.terms = terms
        self.labels = dict(labels)
        self._cells = cells
        self.stat_rows = stat_rows
        self.note = note

    # ── builders ────────────────────────────────────────────────────

    def _body(self, se_wrap: tuple[str, str] = ("(", ")")) -> list[list[str]]:
        rows: list[list[str]] = []
        for term in self.terms:
            est_row = [self.labels.get(term, term)]
            se_row = [""]
            for j in range(len(self.names)):
                est, se = self._cells.get((term, j), ("", ""))
                est_row.append(est)
                se_row.append(f"{se_wrap[0]}{se}{se_wrap[1]}" if se else "")
            rows.append(est_row)
            rows.append(se_row)
        return rows

    def to_frame(self) -> pd.DataFrame:
        """The table as a DataFrame of strings (one column per model)."""
        rows = self._body() + [[label, *vals] for label, vals in self.stat_rows]
        return pd.DataFrame([r[1:] for r in rows], index=[r[0] for r in rows],
                            columns=self.names)

    def __str__(self) -> str:
        rows = [["", *self.names]] + self._body()
        stats = [[label, *vals] for label, vals in self.stat_rows]
        allrows = rows + stats
        widths = [max(len(r[i]) for r in allrows) for i in range(len(rows[0]))]

        def fmt(r: list[str]) -> str:
            first = r[0].ljust(widths[0])
            rest = [c.center(widths[i + 1]) for i, c in enumerate(r[1:])]
            return "  ".join([first, *rest]).rstrip()

        rule = "=" * (sum(widths) + 2 * (len(widths) - 1))
        thin = "-" * len(rule)
        out = [rule, fmt(rows[0]), thin, *[fmt(r) for r in rows[1:]], thin,
               *[fmt(r) for r in stats], rule, self.note]
        return "\n".join(out)

    def __repr__(self) -> str:
        return str(self)

    def to_markdown(self) -> str:
        rows = [["", *self.names]] + self._body()
        stats = [[label, *vals] for label, vals in self.stat_rows]

        def esc(s: str) -> str:
            return s.replace("|", "\\|")

        lines = ["| " + " | ".join(esc(c) for c in rows[0]) + " |",
                 "|" + "|".join([":---"] + [":---:"] * len(self.names)) + "|"]
        lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[1:] + stats]
        return "\n".join(lines) + f"\n\n{self.note}\n"

    def to_latex(self, caption: str = "", label: str = "") -> str:
        """A ``booktabs`` table; stars are written as superscripts."""

        def tex(s: str) -> str:
            for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                         ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"),
                         ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}"),
                         # Bare < and > print as ¡ and ¿ in LaTeX's default
                         # OT1 font encoding (the star note's "p<0.1").
                         ("<", r"\textless{}"), (">", r"\textgreater{}")):
                s = s.replace(a, b)
            return s

        def est(s: str) -> str:
            stars = len(s) - len(s.rstrip("*"))
            core = s.rstrip("*")
            return f"${core}^{{{'*' * stars}}}$" if stars else (f"${core}$" if core else "")

        k = len(self.names)
        lines = [r"\begin{tabular}{l" + "c" * k + "}", r"\toprule",
                 " & " + " & ".join(tex(n) for n in self.names) + r" \\", r"\midrule"]
        for term in self.terms:
            ests, ses = [], []
            for j in range(k):
                e, s = self._cells.get((term, j), ("", ""))
                ests.append(est(e))
                ses.append(f"(${s}$)" if s else "")
            lines.append(tex(self.labels.get(term, term)) + " & " + " & ".join(ests) + r" \\")
            lines.append(" & " + " & ".join(ses) + r" \\")
        if self.stat_rows:  # no rule above an empty block (it doubles \bottomrule)
            lines.append(r"\midrule")
        to_key = {v: k for k, v in _STAT_LABELS.items()}
        for key_label, vals in self.stat_rows:
            shown = _LATEX_STAT_LABELS.get(to_key.get(key_label, ""), tex(key_label))
            lines.append(shown + " & " + " & ".join(tex(v) for v in vals) + r" \\")
        lines += [r"\bottomrule",
                  r"\multicolumn{" + str(k + 1) + r"}{l}{\footnotesize " + tex(self.note) + "}",
                  r"\end{tabular}"]
        body = "\n".join(lines)
        if caption or label:
            head = [r"\begin{table}[htbp]", r"\centering"]
            if caption:
                head.append(r"\caption{" + tex(caption) + "}")
            if label:
                head.append(r"\label{" + label + "}")
            return "\n".join(head + [body, r"\end{table}"])
        return body

    def to_html(self) -> str:
        e = _html.escape
        parts = ["<table>", "<thead><tr><th></th>" + "".join(f"<th>{e(n)}</th>" for n in self.names)
                 + "</tr></thead>", "<tbody>"]
        for r in self._body():
            parts.append("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>")
        for label, vals in self.stat_rows:
            parts.append("<tr><td>" + e(label) + "</td>" + "".join(f"<td>{e(v)}</td>" for v in vals) + "</tr>")
        parts += ["</tbody>", f"<tfoot><tr><td colspan=\"{len(self.names) + 1}\">{e(self.note)}</td></tr></tfoot>",
                  "</table>"]
        return "\n".join(parts)


def etable(
    results: Any,
    *,
    names: Sequence[str] | None = None,
    labels: Mapping[str, str] | None = None,
    keep: Sequence[str] | None = None,
    drop: Sequence[str] | None = None,
    stats: Sequence[str] = ("nobs", "fe", "r2", "pseudo_r2", "vcov"),
    stars: Sequence[float] = (0.1, 0.05, 0.01),
    digits: int = 3,
) -> RegressionTable:
    """Put several results side by side, as in a published regression table.

    Parameters
    ----------
    results : result or sequence of results, or a dict ``{name: result}``
        Any results with a coefficient ``tidy()`` table.
    names : sequence of str, optional
        Column headers.  Default ``(1)``, ``(2)``, ... (or the dict keys).
    labels : dict, optional
        Row labels for terms, e.g. ``{"educ": "Years of schooling"}``.
    keep, drop : sequence of str, optional
        Terms to keep (in this order) or to leave out, e.g. ``drop=["Intercept"]``.
    stats : sequence of str
        Summary rows, from ``"nobs"``, ``"fe"`` (absorbed fixed effects),
        ``"r2"``, ``"adj_r2"``, ``"r2_within"``, ``"pseudo_r2"``, ``"ll"``,
        ``"vcov"``.  A row no
        model reports is left out.
    stars : three p-value cut-offs for ``*``, ``**``, ``***``
        Default ``(0.1, 0.05, 0.01)``; pass ``(0.05, 0.01, 0.001)`` for
        Stata ``esttab``'s default.
    digits : int
        Decimal places for coefficients and standard errors.

    Returns
    -------
    RegressionTable
        ``print()`` it, or call ``.to_latex()``, ``.to_markdown()``,
        ``.to_html()`` or ``.to_frame()``.

    Examples
    --------
    >>> m1 = vm.ols("wage ~ educ", data=df)
    >>> m2 = vm.ols("wage ~ educ + exper", data=df, cluster="firm")
    >>> print(vm.etable([m1, m2], drop=["Intercept"]))
    """
    if isinstance(results, Mapping):
        items = list(results.items())
        if names is None:
            names = [str(k) for k, _ in items]
        models = [v for _, v in items]
    elif isinstance(results, (list, tuple)):
        models = list(results)
    else:
        models = [results]
    if not models:
        raise SpecificationError("etable(): pass at least one result.")
    if names is None:
        names = [f"({i + 1})" for i in range(len(models))]
    names = [str(n) for n in names]
    if len(names) != len(models):
        raise SpecificationError(
            f"etable(): {len(names)} names for {len(models)} models."
        )
    cuts = sorted(float(s) for s in stars)
    if len(cuts) != 3:
        raise SpecificationError("etable(): stars needs three p-value cut-offs.")

    tables = []
    for m in models:
        t = m.tidy()
        if not {"term", "estimate", "std_error", "p_value"} <= set(t.columns):
            raise SpecificationError(
                f"etable(): {type(m).__name__} has no coefficient table."
            )
        tables.append(t)

    order: list[str] = []
    for t in tables:
        for term in t["term"].astype(str):
            if term not in order:
                order.append(term)
    if keep is not None:
        order = [k for k in keep if k in order]
    if drop is not None:
        order = [o for o in order if o not in set(drop)]

    def star(p: Any) -> str:
        if not _finite(p):
            return ""
        return "*" * sum(float(p) < c for c in cuts)

    cells: dict[tuple[str, int], tuple[str, str]] = {}
    for j, t in enumerate(tables):
        for row in t.itertuples(index=False):
            term = str(row.term)
            if term not in order:
                continue
            est = f"{float(row.estimate):.{digits}f}{star(row.p_value)}" if _finite(row.estimate) else ""
            se = f"{float(row.std_error):.{digits}f}" if _finite(row.std_error) else ""
            cells[(term, j)] = (est, se)

    stat_rows: list[tuple[str, list[str]]] = []
    for key in stats:
        vals = [_stat_value(m, key) for m in models]
        if all(v is None or v == "" or (not isinstance(v, str) and not _finite(v)) for v in vals):
            continue
        shown = []
        for v in vals:
            if isinstance(v, str):
                shown.append(v)
            elif key == "nobs" and _finite(v):
                shown.append(f"{int(v):,}")
            elif _finite(v):
                shown.append(f"{float(v):.{digits}f}")
            else:
                shown.append("")
        stat_rows.append((_STAT_LABELS[key], shown))

    c1, c2, c3 = cuts[::-1]
    note = (f"Standard errors in parentheses. * p<{c1:g}, ** p<{c2:g}, *** p<{c3:g}")
    return RegressionTable(
        names=names, terms=order, labels=labels or {}, cells=cells,
        stat_rows=stat_rows, note=note,
    )


__all__ = ["RegressionTable", "etable"]
