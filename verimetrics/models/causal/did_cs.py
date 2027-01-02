import concurrent.futures as _cf
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm as _norm

from verimetrics._version import __version__
from verimetrics.core.base import BaseModel
from verimetrics._internal import errors
from verimetrics._internal.rng import legacy_int_seed
from verimetrics.core.call_capture import capture_call as _capture_call
from verimetrics.core.vcov import resolve_vcov, stamp_vcov
from verimetrics.core.cov_type import validate_cov_type
from verimetrics.errors import ConventionWarning, DataError, SpecificationError
from verimetrics._internal.formula import prepare_data

# Below which the bootstrap permutation loop is run sequentially.  Each
# bootstrap replication recomputes the full ATT (a DR-IPW or OLS 2x2 per
# (g,t) cell), so the process pool pays a fixed spawn + per-item pickling
# overhead (the DataFrame and the full ``verimetrics`` import must be
# re-created in every worker).  For small loops parallelising is a net loss.
# The threshold is deliberately conservative so default behaviour never
# regresses.  Mirrors the convention in ``verimetrics/models/causal/placebo.py``.
_MIN_PARALLEL_ITEMS = 8


def _tidy_att(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Standard tidy columns for a table of ATTs.

    ``term`` labels each row (``g=2004``, ``e=-1``, ``g=2004,t=2006``),
    the key columns are kept after the seven standard columns, and
    ``conf_low``/``conf_high`` are pointwise normal 95% intervals
    (``estimate ± 1.96 · std_error``).  R's ``did`` package reports uniform
    (simultaneous) bands by default, so these are narrower than its
    ``conf.low``/``conf.high``.
    """
    est = frame["att"].to_numpy(dtype=float)
    se = frame["se"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = np.where(se > 0, est / se, np.nan)
    if "p_value" in frame.columns:
        pval = frame["p_value"].to_numpy(dtype=float)
    else:
        pval = 2 * (1 - _norm.cdf(np.abs(stat)))
    short = {"cohort": "g", "time": "t", "lead": "e"}
    labels = [
        ",".join(f"{short.get(k, k)}={int(v) if float(v).is_integer() else v}" for k, v in zip(keys, row))
        for row in frame[keys].itertuples(index=False, name=None)
    ]
    z = float(_norm.ppf(0.975))
    out = pd.DataFrame({
        "term": labels,
        "estimate": est,
        "std_error": se,
        "statistic": stat,
        "p_value": pval,
        "conf_low": est - z * se,
        "conf_high": est + z * se,
    })
    for k in keys:
        out[k] = frame[k].to_numpy()
    return out


class AggteResult(BaseModel):
    """Result of aggregating group-time ATTs following Callaway & Sant'Anna (2021).

    Obtained via :meth:`CsDiDResult.aggte`.  Stores the overall
    aggregated ATT and its standard error, plus a DataFrame of per-level
    ATTs and SEs for the chosen aggregation type.

    References
    ----------
    Callaway, Brantly and Pedro H.C. Sant'Anna. 2021.
    "Difference-in-Differences with Multiple Time Periods."
    *Journal of Econometrics*, Vol. 225, No. 2, pp. 200-230.
    """

    def __init__(
        self,
        *,
        att: float,
        se: float,
        p_value: float,
        type: str,
        att_by: pd.DataFrame,
        overall_weights: dict[str, float],
        method: str,
        call: dict[str, Any],
    ) -> None:
        self.att = att
        self.se = se
        self.p_value = p_value
        self.type = type
        self.att_by = att_by
        self.overall_weights = overall_weights
        self.method = method
        self.call = call
        self.timestamp = __import__("datetime").datetime.now()
        self.package_version = __version__
        self._freeze()

    def tidy(self) -> pd.DataFrame:
        """Per-level ATTs in the standard tidy columns (see :func:`_tidy_att`)."""
        return _tidy_att(self.att_by, [self.att_by.columns[0]])

    def summary(self) -> str:
        type_label = {"dynamic": "Event-Time", "group": "Group", "calendar": "Calendar"}
        lines = [
            f"       Aggregated ATT ({type_label.get(self.type, self.type)})       ",
            "=" * 56,
            f"  Overall ATT  : {self.att:.4f} (se {self.se:.4f}, p {self.p_value:.3f})",
            f"  Method       : {self.method}",
            f"  Aggregation  : {self.type}",
            "",
            "  Per-level ATTs:",
        ]
        for _, row in self.att_by.iterrows():
            level_col = self.att_by.columns[0]
            lines.append(
                f"    {level_col}={int(row[level_col])}: "
                f"ATT={row['att']:.4f} (se {row['se']:.4f})"
            )
        return "\n".join(lines)


class CsDiDResult(BaseModel):
    """Result of Callaway & Sant'Anna (2021) staggered difference-in-differences estimator.

    Implements the Callaway & Sant'Anna (2021) group-time estimator with
    doubly-robust inference (Sant'Anna and Zhao 2020).  Default method (with
    covariates) is ``dripw`` — logit propensity-score weighting plus OLS
    outcome regression.  Without covariates, falls back to outcome-regression
    DiD (``reg``), equivalent to a simple 2×2 OLS interaction.

    Stores group-time average treatment effects ``att_group_time`` (one row per
    cohort×period), the aggregated dynamic ``event_study`` path (lead l ≥ 0),
    and the overall pooled ``att``.  Inference uses influence-function-based
    cluster-robust standard errors when ``method="dripw"``, entity-clustered
    OLS standard errors when ``method="reg"``.
    """

    def __init__(
        self,
        *,
        att_group_time: pd.DataFrame,
        event_study: pd.DataFrame,
        att: float,
        att_se: float,
        att_p: float,
        cohorts: list[int],
        n_periods: int,
        n_obs: int,
        control_cohorts: str,
        method: str,
        summary_text: str,
        call: dict[str, Any],
        cov_type: str = "cluster",
        units: dict[str, Any] | None = None,
    ) -> None:
        # Every unit's cohort (0 = never treated) and cluster, in the order of
        # the RIFs: what R's aggte needs for the weights and their influence.
        self._units = units
        self.att_group_time = att_group_time
        self.event_study = event_study
        self.att = att
        self.att_se = att_se
        self.att_p = att_p
        self.cohorts = cohorts
        self.n_periods = n_periods
        self.n_obs = n_obs
        self.control_cohorts = control_cohorts
        self.method = method
        self.call = call
        self.vcov_label = cov_type
        self.timestamp = __import__("datetime").datetime.now()
        self.package_version = __version__
        self._freeze()

    def tidy(self) -> pd.DataFrame:
        """Group-time ATTs in the standard tidy columns (see :func:`_tidy_att`)."""
        return _tidy_att(self.att_group_time, ["cohort", "time"])

    def summary(self) -> str:
        label = {
            "dripw": "Doubly-robust (IPW + OLS)",
            "reg": "Outcome regression (OLS)",
        }.get(self.method, self.method)
        lines = [
            f"       Staggered DiD ({label}) Results       ",
            "=" * 66,
            f"  Overall ATT           : {self.att:.4f} (se {self.att_se:.4f}, p {self.att_p:.3f})",
            f"  Method                : {self.method}",
            f"  Cov. type             : {self.vcov_label}",
            f"  Cohorts               : {sorted(self.cohorts)}",
            f"  Time periods          : {self.n_periods}",
            f"  Observations          : {self.n_obs}",
            "",
            "  Group-time ATT (post-treatment only):",
        ]
        sub = self.att_group_time
        if len(sub):
            top = sub.sort_values(["cohort", "time"]).head(12)
            for _, row in top.iterrows():
                lines.append(
                    f"    g={int(row['cohort'])} t={int(row['time'])}: "
                    f"ATT={row['att']:.4f} (se {row['se']:.4f})"
                )
        return "\n".join(lines)

    def aggte(self, type: str = "dynamic") -> "AggteResult":
        """Aggregate group-time ATTs following Callaway & Sant'Anna (2021).

        Computes weighted-average treatment effects across the dimensions of
        the group-time ATT matrix:

        * ``type="dynamic"`` — event-time ATTs (leads/lags).  The overall ATT
          averages across **positive** event times only (e ≥ 0), matching R
          ``did::aggte(type="dynamic")``.
        * ``type="group"`` — cohort-specific ATTs.  The overall ATT averages
          across all treated cohorts, weighted by cohort size.
        * ``type="calendar"`` — calendar-time ATTs.  The overall ATT averages
          across all post-treatment time periods.

        Cells are weighted by their cohort's share of units, and standard errors
        come from the aggregated influence function with the term for the
        estimated weights, as R ``did::aggte`` computes them (analytic, no
        bootstrap).  Only when some cell has no influence function (a
        ``method="reg"`` cell in which a unit lacks one of the two periods) do
        the standard errors fall back to averaging cell variances.

        No Stata anchor exists for ``aggte()`` — Stata's ``csdid`` does not
        implement dynamic/group/calendar aggregation.  The sole parity anchor
        is R ``did::aggte()``.

        Parameters
        ----------
        type : {"dynamic", "group", "calendar"}, default "dynamic"
            Aggregation type.

        Returns
        -------
        AggteResult

        References
        ----------
        Callaway, Brantly and Pedro H.C. Sant'Anna. 2021.
        "Difference-in-Differences with Multiple Time Periods."
        *Journal of Econometrics*, Vol. 225, No. 2, pp. 200-230.
        """
        valid_types = ("dynamic", "group", "calendar")
        if type not in valid_types:
            raise SpecificationError(
                f"type must be one of {valid_types}, got {type!r}"
            )

        gt = self.att_group_time.copy()
        if gt.empty:
            raise DataError("No group-time ATTs available for aggregation.")

        if self._units is not None and "rif" in gt.columns and all(
                isinstance(r, pd.Series) for r in gt["rif"]):
            att, se, att_by, weights = _aggregate_cs(
                gt, self._units["G"], self._units["cluster_of"], type)
            p = float(2 * (1 - _norm.cdf(abs(att / se)))) if se > 0 else float("nan")
            return AggteResult(att=att, se=se, p_value=p, type=type, att_by=att_by,
                               overall_weights=weights, method=self.method,
                               call=self.call)
        # Below: cells without an influence function (a reg cell with a unit
        # missing one of its periods).  Point estimates follow R; standard
        # errors are approximations.

        group_col = {"dynamic": "lead", "group": "cohort", "calendar": "time"}[type]

        # ---- Extract entity IDs and build per-level RIFs ----
        # R did::aggte computes per-level IFs via get_agg_inf_func on
        # cell-level inffunc, then overall IF via get_agg_inf_func on
        # per-level IFs.  OE's RIFs from drIfp are DR-IPW influence
        # functions indexed by entity.  We build per-level RIFs as the
        # mean of cell RIFs within each level.
        all_entities = None
        for _, row in gt.iterrows():
            cell_rif = row.get("rif")
            if cell_rif is not None and not (isinstance(cell_rif, float) and np.isnan(cell_rif)):
                all_entities = cell_rif.index.values
                break
        has_rifs = all_entities is not None
        n_entities = len(all_entities) if all_entities is not None else 0

        rif_by_level = {}  # level_val → pd.Series (N-entities)
        if has_rifs:
            assert all_entities is not None
            for val, sub in gt.groupby(group_col):
                level_rifs = pd.DataFrame(index=all_entities)
                for _, row in sub.iterrows():
                    cell_rif = row.get("rif")
                    if cell_rif is None or (isinstance(cell_rif, float) and np.isnan(cell_rif)):
                        continue
                    level_rifs[f"r_{len(level_rifs.columns)}"] = cell_rif.reindex(
                        all_entities
                    ).fillna(0.0).values
                if not level_rifs.empty:
                    rif_by_level[val] = level_rifs.mean(axis=1)

        # ---- per-level aggregation (ATT + per-level SE) ----
        # R computes per-level SEs via get_agg_inf_func → getSE on the
        # cell-level IFs within each level.  For group type, R uses
        # wif=NULL (R source: get_agg_inf_func(... wif = NULL)), so the
        # per-level IF is a simple weighted sum of cell IFs — exactly
        # what our per-level RIF (mean of cell RIFs) replicates.  For
        # dynamic/calendar, R includes a wif correction that OE's RIFs
        # approximate; the weighted-average-of-per-cell-SEs formula
        # happens to match R for those types in our fixtures.
        levels = []
        for val, sub in gt.groupby(group_col):
            w = sub["n_treat"].values.astype(float)
            att_val = float(np.average(sub["att"].values, weights=w))
            if type == "group" and val in rif_by_level:
                level_rif = rif_by_level[val]
                # Center the RIF before computing the second moment to
                # match R did::getSE, which uses mean(IF^2)/n where IF
                # has mean zero by construction.  Our RIFs are IF+ATT,
                # so mean(RIF^2) = var(IF)+ATT^2 — the ATT^2 term must
                # be removed via centering.  Source: did:::getSE
                # (sqrt(mean(thisinffunc^2)/n)) where inffunc satisfies
                # mean(inffunc)=0.
                lc = level_rif.values - level_rif.mean()
                se_val = float(np.sqrt(np.mean(lc ** 2) / n_entities))
            else:
                se_val = float(np.sqrt(np.average(sub["se"].values ** 2, weights=w)))
            levels.append({group_col: int(val), "att": att_val, "se": se_val})

        att_by = pd.DataFrame(levels).sort_values(group_col).reset_index(drop=True)
        att_by["p_value"] = 2 * (1 - _norm.cdf(
            np.abs(att_by["att"] / att_by["se"].replace(0, np.nan))
        ))

        # ---- overall ATT ----
        if type == "dynamic":
            pos = att_by[att_by[group_col] >= 0]
            if pos.empty:
                raise DataError("No positive event times found for dynamic aggregation.")
            overall_att = float(pos["att"].mean())
            overall_weights = {f"e={int(r[group_col])}": 1.0 / len(pos) for _, r in pos.iterrows()}
        elif type == "group" and self._units is not None:
            # R weights cohorts by their share of units (pgg), not equally.
            share = np.array([float(np.mean(self._units["G"] == g)) for g in att_by[group_col]])
            share = share / share.sum()
            overall_att = float(att_by["att"].to_numpy() @ share)
            overall_weights = {f"{group_col}={int(g)}": float(w)
                               for g, w in zip(att_by[group_col], share)}
        else:
            overall_att = float(att_by["att"].mean())
            overall_weights = {f"{group_col}={int(r[group_col])}": 1.0 / len(att_by) for _, r in att_by.iterrows()}

        # ---- overall SE via influence-function aggregation ----
        # R does this in two stages: per-level IFs → overall IF via
        # get_agg_inf_func.  The divisor is n_entities (matching R's
        # getSE: sqrt(mean(IF²)/n) where n = unique entity count).
        if has_rifs:
            if type == "dynamic":
                pos_leads = sorted(
                    v for v in att_by[group_col].values if v >= 0
                )
                pos_ifs = pd.DataFrame(
                    {e: rif_by_level[e] for e in pos_leads if e in rif_by_level}
                )
                if not pos_ifs.empty:
                    agg_rif = pos_ifs.mean(axis=1)
                    agg_c = agg_rif - agg_rif.mean()
                    overall_se = float(np.sqrt(np.sum(agg_c ** 2) / (n_entities ** 2)))
                else:
                    overall_se = float(att_by["se"].mean())

            elif type == "group":
                if rif_by_level:
                    level_df = pd.DataFrame(rif_by_level)
                    cohort_w = np.array([
                        float(gt[gt["cohort"] == g]["n_treat"].sum())
                        for g in level_df.columns
                    ])
                    cohort_w_norm = cohort_w / cohort_w.sum() if cohort_w.sum() > 0 else np.ones(len(cohort_w)) / len(cohort_w)
                    agg_rif = level_df.mul(cohort_w_norm, axis=1).sum(axis=1)
                    agg_c = agg_rif - agg_rif.mean()
                    overall_se = float(np.sqrt(np.sum(agg_c ** 2) / (n_entities ** 2)))
                else:
                    overall_se = float(att_by["se"].mean())

            else:  # calendar
                if rif_by_level:
                    level_df = pd.DataFrame(rif_by_level)
                    agg_rif = level_df.mean(axis=1)
                    agg_c = agg_rif - agg_rif.mean()
                    overall_se = float(np.sqrt(np.sum(agg_c ** 2) / (n_entities ** 2)))
                else:
                    overall_se = float(att_by["se"].mean())
        else:
            overall_se = float(att_by["se"].mean())

        overall_p = float(2 * (1 - _norm.cdf(
            abs(overall_att / overall_se)
        ))) if overall_se > 0 else float("nan")

        return AggteResult(
            att=overall_att,
            se=overall_se,
            p_value=overall_p,
            type=type,
            att_by=att_by,
            overall_weights=overall_weights,
            method=self.method,
            call=self.call,
        )


def _first_treat_period(treat: pd.Series, time: pd.Series, entity: pd.Series) -> pd.Series:
    """Return the first period in which each entity is treated (inf if never)."""
    df = pd.DataFrame({"e": entity.values, "t": time.values, "d": treat.values.astype(int)})
    first = df[df["d"] == 1].groupby("e")["t"].min()
    out = pd.Series(np.inf, index=df["e"].unique())
    out.update(first)
    return out.reindex(entity.values)


def _full_sample_rif(
    if_cell: np.ndarray, cell_ids: np.ndarray, att: float, all_entities: np.ndarray,
) -> pd.Series:
    """Full-sample RIF of one ATT(g,t) cell, as R ``did::att_gt`` builds it.

    ``if_cell`` is the influence function on the cell's own units (mean zero,
    normalized by the cell size ``N_cell``).  R rescales it to the whole sample
    of ``N`` units: ``IF_i * N / N_cell`` for the cell's units and 0 for every
    other unit, so that ``SE = sqrt(mean(IF**2) / N)`` equals the cell's own
    ``sqrt(sum(IF_cell**2)) / N_cell``.  The stored RIF adds the ATT back, so
    ``RIF - ATT`` is that influence function and ``mean(RIF) = ATT``.

    Earlier versions filled 0 outside the cell without the ``N / N_cell``
    factor and centred on the sample mean, which is right only when the cell
    holds every unit (one treated cohort, never-treated controls, as in the
    parity fixtures); with several cohorts the standard errors were off.
    """
    n_full = len(all_entities)
    f = pd.Series(np.asarray(if_cell, dtype=float) * (n_full / len(cell_ids)),
                  index=cell_ids)
    return f.reindex(all_entities).fillna(0.0) + att


def _if_se(f: np.ndarray, cluster_of: np.ndarray | None = None) -> float:
    """R ``did:::getSE``: ``sqrt(mean(f**2) / N)``, or with clusters other than
    the unit ``sqrt(sum_c (sum_{i in c} f_i)**2) / N``."""
    f = np.asarray(f, dtype=float)
    n = len(f)
    if cluster_of is None:
        v = float(np.mean(f ** 2) / n)
    else:
        sums = pd.Series(f).groupby(np.asarray(cluster_of)).sum().to_numpy()
        v = float(np.sum(sums ** 2) / n ** 2)
    return float(np.sqrt(v)) if v > 0 else float("nan")


def _cell_reg_panel(
    sub: pd.DataFrame, y: str, entity: str, time: str, gco: float, t: float,
    pre: float, all_entities: np.ndarray, cluster_of: np.ndarray | None,
) -> dict | None:
    """Outcome-regression ATT(g,t) without covariates on a balanced 2x2 cell.

    R ``DRDID::reg_did_panel`` with an intercept only: the ATT is the mean
    change of the cohort minus the mean change of the controls, and the
    influence function on the cell's units is
    ``D (dY - mu1) / p1 - (1 - D) (dY - mu0) / p0``; it is rescaled to the full
    sample by :func:`_full_sample_rif`.  Returns ``None`` when some unit in the
    cell lacks one of the two periods (the caller then falls back to the
    stacked 2x2 regression).

    Earlier versions always ran the stacked regression with statsmodels'
    cluster-robust errors, whose finite-sample factor ``G/(G-1) (N-1)/(N-K)``
    R's analytic standard error does not apply (0.02334 against R's 0.02325 for
    the first ``mpdta`` cell), and kept no RIF, so aggregated standard errors
    fell back to an average of cell variances.
    """
    wide = sub.pivot_table(index=entity, columns=time, values=y, aggfunc="first")
    if pre not in wide.columns or t not in wide.columns or wide[[pre, t]].isna().any().any():
        return None
    counts = sub.groupby(entity)[time].nunique()
    if (counts != 2).any():
        return None
    dy = (wide[t] - wide[pre]).to_numpy(dtype=float)
    g_of = sub.groupby(entity)["__g"].first().reindex(wide.index)
    D = (g_of == gco).to_numpy()
    n_treat, n_ctrl = int(D.sum()), int((~D).sum())
    if n_treat < 1 or n_ctrl < 1:
        return None
    p1, p0 = D.mean(), 1.0 - D.mean()
    mu1, mu0 = float(dy[D].mean()), float(dy[~D].mean())
    att = mu1 - mu0
    if_cell = np.where(D, (dy - mu1) / p1, 0.0) - np.where(~D, (dy - mu0) / p0, 0.0)
    rif = _full_sample_rif(if_cell, wide.index.to_numpy(), att, all_entities)
    se = _if_se(rif.to_numpy() - att, cluster_of)
    p = float(2 * (1 - _norm.cdf(abs(att / se)))) if se > 0 else float("nan")
    return {
        "cohort": int(gco), "time": int(t), "lead": int(t - gco),
        "att": att, "se": se, "p_value": p,
        "n_treat": n_treat, "n_control": n_ctrl, "rif": rif,
    }


def _wif(cell_groups: np.ndarray, pg: np.ndarray, G_units: np.ndarray) -> np.ndarray:
    """R ``did:::wif``: influence of estimating the aggregation weights.

    ``pg[k]`` is the share of units in the cohort of the k-th selected cell,
    ``G_units`` every unit's cohort (0 for never treated).  Returns the
    ``N x K`` matrix ``if1 - if2`` of R/compute.aggte.R.
    """
    centered = (G_units[:, None] == np.asarray(cell_groups)[None, :]).astype(float) - pg[None, :]
    spg = float(np.sum(pg))
    if1 = centered / spg
    if2 = centered.sum(axis=1)[:, None] * (pg / spg ** 2)[None, :]
    return if1 - if2


def _aggregate_cs(
    gt: pd.DataFrame, G_units: np.ndarray, cluster_of: np.ndarray | None, type: str,
) -> tuple[float, float, pd.DataFrame, dict[str, float]]:
    """Callaway-Sant'Anna aggregation exactly as R ``did::aggte`` (analytic SE).

    ``gt`` holds the post-treatment cells with their full-sample RIF
    (``RIF - ATT`` is R's influence function).  Weights are cohort shares
    ``pg = P(G = g)`` over all units; ``simple``, the levels of ``dynamic`` and
    ``calendar`` and the overall ``group`` estimate add the influence of
    estimating those weights (``_wif``).  Returns ``(att, se, by_level,
    overall_weights)``.
    """
    att = gt["att"].to_numpy(dtype=float)
    cohort = gt["cohort"].to_numpy()
    inf = np.column_stack([r.to_numpy(dtype=float) - a for r, a in zip(gt["rif"], att)])
    shares = {g: float(np.mean(G_units == g)) for g in np.unique(cohort)}
    pg = np.array([shares[g] for g in cohort])

    def agg(which: np.ndarray, with_wif: bool) -> tuple[float, np.ndarray]:
        w = pg[which] / pg[which].sum()
        f = inf[:, which] @ w
        if with_wif:
            f = f + _wif(cohort[which], pg[which], G_units) @ att[which]
        return float(att[which] @ w), f

    if type == "simple":
        a, f = agg(np.arange(len(att)), True)
        weights = {f"g={int(g)},t={int(t)}": float(w) for g, t, w in
                   zip(cohort, gt["time"], pg / pg.sum())}
        return a, _if_se(f, cluster_of), pd.DataFrame(), weights

    col = {"dynamic": "lead", "group": "cohort", "calendar": "time"}[type]
    key = gt[col].to_numpy()
    levels, level_att, level_inf = [], [], []
    for val in np.unique(key):
        which = np.flatnonzero(key == val)
        a, f = agg(which, with_wif=(type != "group"))
        levels.append({col: int(val), "att": a, "se": _if_se(f, cluster_of)})
        level_att.append(a)
        level_inf.append(f)
    by = pd.DataFrame(levels)
    la, li = np.array(level_att), np.column_stack(level_inf)
    if type == "group":
        gp = np.array([shares[v] for v in by["cohort"]])
        w = gp / gp.sum()
        overall_f = li @ w + _wif(by["cohort"].to_numpy(), gp, G_units) @ la
        overall = float(la @ w)
        weights = {f"cohort={int(v)}": float(x) for v, x in zip(by["cohort"], w)}
    else:
        keep = by[col].to_numpy() >= 0
        overall = float(la[keep].mean())
        overall_f = li[:, keep].mean(axis=1)
        weights = {f"{col}={int(v)}": 1.0 / keep.sum() for v in by[col][keep]}
    by["p_value"] = 2 * (1 - _norm.cdf(np.abs(by["att"] / by["se"].replace(0, np.nan))))
    return overall, _if_se(overall_f, cluster_of), by, weights


def _cell_dripw(
    sub: pd.DataFrame,
    y: str,
    entity: str,
    time: str,
    treatment: str,
    gco: float,
    t: float,
    pre: float,
    covariates: list[str],
    cluster: str,
    all_entities: np.ndarray,
    cluster_of: np.ndarray | None = None,
) -> dict:
    """CS2021 doubly-robust ATT(g,t) for one cell (Sant'Anna & Zhao 2020 / DRDID ``drdid_panel``).

    Implements the influence-function-based DR-DiD estimator.  For each entity,
    the cell-level influence function is

        att_inf_func_i = inf_treat_i - inf_control_i

    where each component carries the bias-correcting terms for the estimated
    propensity score (logit) and outcome regression (OLS).  The stored
    per-entity ``RIF`` is shifted so that ``mean(RIF) = ATT(g,t)``:

        RIF_i = att_inf_func_i + ATT(g,t)

    The standard error uses the full-sample influence function of R ``did``'s
    ``att_gt``: the cell's influence function times ``N / N_cell`` for the
    cell's units and 0 for the others (see :func:`_full_sample_rif`).  See the
    ``DRDID`` (Sant'Anna & Zhao 2020) reference.
    """
    import statsmodels.api as sm

    # Merge pre and post to get ΔY per entity
    pre_df = sub[sub[time] == pre].copy()
    post_df = sub[sub[time] == t].copy()
    merged = pre_df.merge(
        post_df[[entity, y]], on=entity, suffixes=("_pre", "_post"), how="inner"
    )
    merged["dy"] = merged[f"{y}_post"] - merged[f"{y}_pre"]
    D = (merged["__g"] == gco).astype(float).values
    n_treat = int(D.sum())
    n_ctrl = int((~D.astype(bool)).sum())
    n_entities = len(merged)
    entity_ids = merged[entity].values

    if n_treat < 1 or n_ctrl < 2:
        return {
            "cohort": int(gco), "time": int(t), "lead": int(t - gco),
            "att": float("nan"), "se": float("nan"), "p_value": float("nan"),
            "n_treat": n_treat, "n_control": n_ctrl, "rif": None,
        }

    dy = merged["dy"].values.astype(float)

    # ---------- PS model (logit) ----------
    X = sm.add_constant(merged[covariates].values.astype(float))
    logit_fit = sm.Logit(D, X).fit(disp=False, maxiter=200)
    ps = np.minimum(logit_fit.predict(X), 1 - 1e-6)

    # ---------- Outcome regression (WLS on controls, weights = 1-D) ----------
    weights_ols = 1.0 - D
    ctrl = ~D.astype(bool)
    wls = sm.WLS(dy[ctrl], X[ctrl], weights=weights_ols[ctrl]).fit()
    out_delta = X @ wls.params

    # ---------- DR weights ----------
    trim_ps = np.ones(n_entities, dtype=bool)
    trim_ps[D == 0] = ps[D == 0] < 0.995
    w_treat = trim_ps * D
    w_cont = trim_ps * ps * (1.0 - D) / np.clip(1.0 - ps, 1e-15, None)
    mw_treat = float(np.mean(w_treat))
    mw_cont = float(np.mean(w_cont))

    dr_att_treat = w_treat * (dy - out_delta)
    dr_att_cont = w_cont * (dy - out_delta)
    eta_treat = float(np.mean(dr_att_treat) / mw_treat)
    eta_cont = float(np.mean(dr_att_cont) / mw_cont)
    dr_att = eta_treat - eta_cont

    # ---------- OLS asymptotic-linear representation ----------
    wols_x = weights_ols[:, None] * X
    wols_eX = weights_ols[:, None] * (dy - out_delta)[:, None] * X
    XpX = (wols_x.T @ X) / n_entities
    XpX_inv = np.linalg.inv(XpX)
    asy_lin_rep_wols = wols_eX @ XpX_inv

    # ---------- logit asymptotic-linear representation ----------
    W = ps * (1.0 - ps)
    score_ps = (D - ps)[:, None] * X
    XtWX_ps = X.T @ (W[:, None] * X)
    Hessian_ps = np.linalg.inv(XtWX_ps) * n_entities
    asy_lin_rep_ps = score_ps @ Hessian_ps

    # ---------- treated-component influence function ----------
    inf_treat_1 = dr_att_treat - w_treat * eta_treat
    M1 = (w_treat[:, None] * X).sum(axis=0) / n_entities
    inf_treat_2 = asy_lin_rep_wols @ M1
    inf_treat = (inf_treat_1 - inf_treat_2) / mw_treat

    # ---------- control-component influence function (with correction terms) ----------
    inf_cont_1 = dr_att_cont - w_cont * eta_cont
    M2 = ((w_cont * (dy - out_delta - eta_cont))[:, None] * X).sum(axis=0) / n_entities
    inf_cont_2 = asy_lin_rep_ps @ M2
    M3 = (w_cont[:, None] * X).sum(axis=0) / n_entities
    inf_cont_3 = asy_lin_rep_wols @ M3
    inf_control = (inf_cont_1 + inf_cont_2 - inf_cont_3) / mw_cont

    att_inf_func = inf_treat - inf_control
    rif_series = _full_sample_rif(att_inf_func, entity_ids, dr_att, all_entities)
    se = _if_se(rif_series.to_numpy() - dr_att, cluster_of)
    p_val = float(2 * (1 - _norm.cdf(abs(dr_att / se)))) if (se > 0 and np.isfinite(se)) else float("nan")

    return {
        "cohort": int(gco), "time": int(t), "lead": int(t - gco),
        "att": float(dr_att), "se": se, "p_value": p_val,
        "n_treat": n_treat, "n_control": n_ctrl, "rif": rif_series,
    }


def _staggered_hac_se(
    gt: pd.DataFrame,
    rif_matrix: pd.DataFrame,
    all_entities: np.ndarray,
    cluster_se: float,
    lags: int,
) -> float:
    """Newey-West temporal correction on the aggregated influence function.

    **PROJECT CONVENTION -- not externally validated.** The cluster-robust SE
    (``cluster_se``) already absorbs arbitrary within-entity across-time
    correlation by summing each entity's influence function before aggregation.
    This adds a Newey-West Bartlett-kernel correction for *common time shocks*:
    temporal autocorrelation of the per-time aggregated influence sums across
    entities.

    The correction is a multiplicative factor ``f = 1 + 2 * sum_{l=1}^{L}
    (1 - l/(L+1)) * rho_l`` applied to the cluster variance, where ``rho_l`` is
    the lag-``l`` autocorrelation of the demeaned per-time series ``U_t``. At
    ``lags=0`` the factor is exactly 1, so the result equals the cluster-robust
    SE. Under positive autocorrelation the SE is inflated. The Bartlett lag
    window keeps ``f >= 0`` for ``|rho_l| <= 1`` (floored at 0 defensively).

    ``U_t`` is the cross-entity sum of the per-time influence contribution:
    for ``method="dripw"`` it is built from the per-entity RIF columns of
    ``rif_matrix``; for ``method="reg"`` (no per-entity RIF) it is the per-cell
    ATT sum at time ``t`` (a coarser proxy). See the estimator docstring for
    the full caveat.
    """
    times = np.sort(gt["time"].unique())
    if len(times) <= 1 or lags < 1:
        return cluster_se
    if not rif_matrix.empty:
        cell_times = gt.loc[rif_matrix.columns, "time"].values
        U = np.array([
            float(rif_matrix.loc[:, cell_times == t].values.sum())
            for t in times
        ])
    else:
        U = (
            gt.groupby("time")["att"]
            .sum()
            .reindex(times)
            .values.astype(float)
        )
    U = U - U.mean()
    T = len(U)
    gamma0 = float(np.sum(U ** 2)) / T
    if gamma0 <= 0:
        return cluster_se
    factor = 1.0
    for lag in range(1, lags + 1):
        if lag >= T:
            break
        gammal = float(np.sum(U[:-lag] * U[lag:])) / (T - lag)
        rho = gammal / gamma0
        factor += 2.0 * (1.0 - lag / (lags + 1.0)) * rho
    factor = max(factor, 0.0)
    return float(np.sqrt(cluster_se ** 2 * factor))


def _one_bootstrap_rep(
    boot_entities: np.ndarray,
    df: pd.DataFrame,
    entity: str,
    y: str,
    time: str,
    treatment: str,
    control_cohorts: str,
    all_times: np.ndarray,
    method: str,
    covariates: list[str] | None,
    cluster: str,
    entities_unique: np.ndarray,
) -> float | None:
    """Compute one bootstrap replication's aggregated ATT.

    Pure worker for the entity-resampling bootstrap in :func:`did_cs`.  Takes
    a pre-generated resample array plus the (read-only) static inputs and
    returns the weighted-average ATT for that replication, or ``None`` if no
    cohort x post-period cell produced a finite ATT.  Kept at module level so
    it is picklable across ``ProcessPoolExecutor`` (Windows spawn).

    The body is identical to the sequential loop in :func:`did_cs`; only the
    resample is passed in instead of drawn inside the worker, which keeps the
    deterministic draw order the parent ``RandomState`` produced.
    """
    import statsmodels.api as sm

    boot_df = pd.concat([df[df[entity] == e] for e in boot_entities], ignore_index=True)
    boot_g = _first_treat_period(boot_df[treatment], boot_df[time], boot_df[entity])
    boot_df["__g"] = boot_g.values
    boot_never = boot_df["__g"] == np.inf
    boot_cohorts = sorted(s for s in boot_df["__g"].unique() if np.isfinite(s))

    boot_rows = []
    for gco in boot_cohorts:
        gco = float(gco)
        # Base period: the last period before the cohort starts (R did's
        # varying base).  With consecutive periods this is g - 1; a panel that
        # skips g - 1 (biennial data, a missing year) uses the period before.
        earlier = all_times[all_times < gco]
        if len(earlier) == 0:
            continue
        pre = earlier.max()
        for t in all_times:
            if t < gco:
                continue
            if control_cohorts == "not_yet_treated":
                ctrl_mask = (boot_df["__g"] > t) | boot_never
            else:
                ctrl_mask = boot_never
            sub = boot_df[(((boot_df["__g"] == gco) | ctrl_mask) & (boot_df[time].isin([pre, t])))]
            if sub.empty:
                continue
            sub = sub.copy()
            if method == "dripw" and covariates:
                try:
                    res = _cell_dripw(sub, y, entity, time, treatment,
                                      gco, t, pre, covariates, cluster,
                                      entities_unique)
                    if np.isfinite(res["att"]):
                        boot_rows.append({"att": res["att"], "n_treat": res["n_treat"]})
                except Exception:
                    continue
            else:
                sub["__post"] = (sub[time] == t).astype(int)
                sub["__grp"] = (sub["__g"] == gco).astype(int)
                sub["__D"] = sub["__post"] * sub["__grp"]
                yv = sub[y].values.astype(float)
                Xv = np.column_stack([
                    np.ones(len(sub)),
                    sub["__post"].values,
                    sub["__grp"].values,
                    sub["__D"].values,
                ]).astype(float)
                try:
                    fit = sm.OLS(yv, Xv).fit(cov_type="cluster", cov_kwds={"groups": sub[cluster].values})
                    att = float(fit.params[3])
                    n_treat = int(((sub["__g"] == gco) & (sub[time] == t)).sum())
                    boot_rows.append({"att": att, "n_treat": n_treat})
                except Exception:
                    continue

    if boot_rows:
        boot_gt = pd.DataFrame(boot_rows)
        return float(np.average(boot_gt["att"], weights=boot_gt["n_treat"]))
    return None


def did_cs(
    data: pd.DataFrame,
    *,
    outcome: str,
    entity: str,
    time: str,
    treatment: str | None = None,
    cohort: str | None = None,
    covariates: list[str] | None = None,
    method: str | None = None,
    cluster: str | None = None,
    vcov: str | None = None,
    lags: int | None = None,
    control_cohorts: str = "not_yet_treated",
    bootstrap: bool = False,
    reps: int = 500,
    seed: int | np.random.Generator | None = None,
    parallel: bool = False,
) -> CsDiDResult:
    """Callaway & Sant'Anna (2021) staggered difference-in-differences.

    Implements the Callaway & Sant'Anna (2021) group-time estimator.  Two
    estimation methods:

    * ``method="dripw"`` — doubly-robust (logit propensity score + OLS outcome
      regression), the default when ``covariates`` are provided.
    * ``method="reg"`` — outcome-regression DiD via a 2×2 OLS interaction
      (post × treated), the default when ``covariates`` are **not** provided.

    Each cohort ``g`` is compared, period by period, to a control group of
    never-treated units (plus optionally not-yet-treated units).  Standard
    errors are influence-function-based cluster-robust when ``dripw``, or
    entity-clustered OLS when ``reg``.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data.  ``treatment`` must be a binary indicator that turns on at
        treatment and stays on (staggered adoption).
    outcome : str
        Outcome column.
    entity, time : str
        Panel entity and time columns.
    treatment : str, optional
        Binary treatment-indicator column that turns on at treatment and
        stays on.  Give this or *cohort*, not both.
    cohort : str, optional
        First treated period of each unit (Stata ``csdid``'s ``gvar``, R
        ``did``'s ``gname``).  ``0``, missing or infinite marks a unit that is
        never treated.  Give this or *treatment*, not both.
    covariates : list of str, optional
        Covariate column names for the doubly-robust estimator.  Ignored when
        ``method="reg"``.
    method : {"dripw", "reg"}, optional
        Estimation method.  Defaults to ``"dripw"`` when ``covariates`` are
        provided, ``"reg"`` otherwise.
    cluster : str, optional
        Column for clustered standard errors (defaults to *entity*).
    vcov : str, optional
        Standard errors; the vocabulary is shared by every estimator
        and case-insensitive (see :mod:`verimetrics.core.vcov`).
        Default (``None``): cluster-robust on *cluster*, or on *entity* when
        no cluster is named.  Also ``"cluster"``, ``"HAC"`` (experimental; set
        *lags*).
    lags : int, optional
        Number of Newey-West lags for ``vcov="HAC"``. Required (and must be
        ``>= 1``) when ``vcov="HAC"``.
    control_cohorts : {"not_yet_treated", "never_treated"}, default "not_yet_treated"
        Control group definition.  ``"not_yet_treated"`` uses both not-yet-treated
        and never-treated units as controls (the CS universal base);
        ``"never_treated"`` uses only the never-treated as the control group.
    bootstrap : bool, default False
        If True, compute bootstrap confidence intervals for the overall ATT
        by resampling entities.  When False (default), uses analytic SEs.
    reps : int, default 500
        Number of bootstrap replications (only used when ``bootstrap=True``).
    seed : int or numpy.random.Generator, optional
        Random seed for reproducible bootstrap.
    parallel : bool, default False
        If True and ``bootstrap=True`` with at least ``_MIN_PARALLEL_ITEMS``
        replications, run the bootstrap resamples across a process pool
        (``ProcessPoolExecutor``) instead of sequentially.  Sequential and
        parallel paths are bit-identical: the resample sequence is drawn from
        the seeded ``RandomState`` in the parent process and passed to each
        worker, so the deterministic draw order is preserved.  The loop runs
        sequentially below ``_MIN_PARALLEL_ITEMS`` to avoid spawn overhead.

    Returns
    -------
    CsDiDResult

    Notes
    -----
    Stata reference implementation: ``csdid`` and ``drdid`` packages by
    Fernando Rios-Avila — see the `stpackages repository
    <https://github.com/friosavila/stpackages/tree/main/csdid>`_ and
    `drdid <https://github.com/friosavila/stpackages/tree/main/drdid>`_.

    With ``method="dripw"`` the ATT(g,t) influence function follows
    Sant'Anna & Zhao (2020), as implemented in the R ``DRDID`` package
    (``drdid_panel`` / the ``trad`` method, which is ``csdid``'s default
    ``dripw``).  For each cell, with propensity score ``ps`` (logit of the
    group indicator on covariates, controls trimmed at ``ps < 0.995``),
    outcome regression ``m0`` (WLS of ``ΔY`` on covariates, weighted by
    ``1 - D``), and weights ``w_treat = ps·D``,
    ``w_cont = ps·(1-D)/(1-ps)``::

        att_inf_func = inf_treat - inf_control

        inf_treat  = (dr_att_treat - w_treat·eta_treat - asy_lin_rep_wols·M1) / mw_treat
        inf_control = (dr_att_cont - w_cont·eta_cont
                       + asy_lin_rep_ps·M2 - asy_lin_rep_wols·M3) / mw_cont

    where the ``asy_lin_rep_*`` terms are the asymptotic-linear
    representations of the estimated propensity-score and outcome-regression
    coefficients (the bias-correcting nuisance-parameter corrections).  The
    stored per-entity ``RIF`` is shifted so ``mean(RIF) = ATT(g,t)``.

    Per-cell cluster-robust SE uses the full-sample influence function,
    ``V = Σ_i (RIF_i - mean(RIF))² / N²`` (``N`` = full-sample entity count,
    no small-sample correction).  The overall pooled SE aggregates the
    per-entity RIFs across post-treatment cells with equal weight
    (``1/K``) and applies the same full-sample IF variance.

    **HAC caveat (experimental, project convention -- not externally
    validated).**  ``vcov="HAC"`` is accepted for API symmetry with the
    other estimators, but it is *not* a canonical staggered-DiD variance.  The
    cluster-robust SE already absorbs arbitrary within-entity (across-time)
    correlation by summing each entity's influence function before aggregation.
    The HAC correction instead adds a Newey-West Bartlett-kernel adjustment for
    *common time shocks* -- temporal autocorrelation of the per-time aggregated
    influence sums across entities (see :func:`_staggered_hac_se`).  It reduces
    exactly to the cluster-robust SE when ``lags=0``, and inflates the SE under
    positive autocorrelation.  No Stata/R reference implements staggered-DiD HAC
    (the area is contested: Bacon decomposition, Callaway-Sant'Anna, etc.), so
    this is a documented project convention only.  A ``UserWarning`` is raised
    whenever ``vcov="HAC"`` is used.  Prefer ``vcov="cluster"`` for
    publication.

    csdid parity (aggregated SE).  The aggregated ATT and its SE are validated
    against Callaway & Sant'Anna's own aggregation, NOT against Stata's
    ``csdid_estat simple`` command.  Concretely the OE aggregated SE equals
    what ``csdid`` itself produces from its saved influence functions —
    ``csdid y x z, saverif(rif)`` followed by ``csdid_stats simple`` — and
    what the ``did`` R package computes in ``aggte(type="simple")``
    (``getSE`` = ``sqrt(mean(if²)/n)`` = ``sqrt(Σ_i if_i² / N²)``).  Both give
    the same value as OE (balanced fixture 0.41781627, unbalanced 0.62720813).
    WARNING: Stata's ``csdid_estat simple`` is buggy in the installed csdid
    version (v1.6/v1.58).  It posts the raw per-(g,t) VCoV and prints element
    [1,1] of it — i.e. the *first, pre-treatment* cell's SE (0.7479047
    balanced, 0.47824472 unbalanced) — as the "simple" ATT SE, which is not an
    aggregation SE at all.  Do NOT use ``csdid_estat simple`` output as a
    reference for the aggregated SE; use ``csdid_stats`` (or the ``did`` R
    package) instead.  csdid's ``csdid_estat simple`` delta-method code
    (``(r1,r2)*e(V_attgt)*(r1,r2)'``) is a different, non-canonical variance
    estimator that the ``did`` package does not implement and that differs from
    the influence-function aggregation above.
    """
    data = prepare_data(data, cluster)
    # Cluster on the entity unless another cluster is named (Callaway-Sant'Anna).
    if (treatment is None) == (cohort is None):
        raise SpecificationError("did_cs(): give exactly one of treatment= or cohort=.")
    if cohort is not None:
        for col in (cohort, time):
            if col not in data.columns:
                raise errors.missing_column_error(col, data.columns.tolist())
        # Staggered adoption: treated from the first treated period onward.
        g = pd.to_numeric(data[cohort], errors="coerce")
        g = g.where(np.isfinite(g) & (g != 0))
        treatment = "_oe_treated"
        while treatment in data.columns:
            treatment = "_" + treatment
        data = data.assign(**{treatment: (g.notna() & (data[time] >= g)).astype(int)})
    assert treatment is not None
    _cluster_eff = cluster if cluster is not None else entity
    vcov_token = resolve_vcov(
        vcov, estimator="did_cs()", cluster=_cluster_eff, robust=None,
        accepted={"cluster", "HAC"},
    )
    _internal_cov = vcov_token
    result = _did_cs_fit(
        data=data,
        y=outcome,
        entity=entity,
        time=time,
        treatment=treatment,
        covariates=covariates,
        method=method,
        cluster=_cluster_eff,
        cov_type=_internal_cov,
        lags=lags,
        control_cohorts=control_cohorts,
        bootstrap=bootstrap,
        bootstrap_reps=reps,
        seed=seed,
        parallel=parallel,
    )
    return stamp_vcov(result, vcov_token)


def _did_cs_fit(
    data: pd.DataFrame,
    y: str,
    entity: str,
    time: str,
    treatment: str,
    covariates: list[str] | None = None,
    method: str | None = None,
    cluster: str | None = None,
    cov_type: str = "cluster",
    lags: int | None = None,
    control_cohorts: str = "not_yet_treated",
    bootstrap: bool = False,
    bootstrap_reps: int = 500,
    seed: int | np.random.Generator | None = None,
    parallel: bool = False,
    ) -> CsDiDResult:
    if method is None:
        method = "dripw" if (covariates is not None and len(covariates) > 0) else "reg"

    if method not in ("dripw", "reg"):
        raise SpecificationError(f"method must be 'dripw' or 'reg', got {method!r}")

    if covariates is None:
        covariates = []

    if cluster is None:
        cluster = entity

    cov_type = validate_cov_type(
        cov_type,
        accepted={"cluster", "HAC"},
        estimator="did_cs()",
    )
    if cov_type == "HAC":
        if lags is None:
            raise SpecificationError("lags= must be provided when cov_type='HAC'.")
        if lags < 0:
            raise SpecificationError("lags= must be a non-negative integer when cov_type='HAC'.")
        warnings.warn(
            "cov_type='HAC' on did_cs() is experimental and a PROJECT CONVENTION "
            "(Newey-West temporal correction on the aggregated influence function). It is "
            "NOT externally validated against Stata/R, and staggered-DiD HAC inference is a "
            "contested area. Prefer cluster-robust SEs (cov_type='cluster', the default) for "
            "publication.",
            ConventionWarning,
            stacklevel=2,
        )

    call = _capture_call(
        y=y, entity=entity, time=time, treatment=treatment,
        covariates=covariates, method=method,
        cluster=cluster, cov_type=cov_type, lags=lags,
        control_cohorts=control_cohorts,
        bootstrap=bootstrap, bootstrap_reps=bootstrap_reps, seed=seed,
        parallel=parallel,
    )

    df = data.copy()
    for col in (y, entity, time, treatment):
        if col not in df.columns:
            from verimetrics._internal import errors
            raise errors.missing_column_error(col, df.columns.tolist())

    for c in covariates:
        if c not in df.columns:
            from verimetrics._internal import errors
            raise errors.missing_column_error(c, df.columns.tolist())

    if control_cohorts not in ("not_yet_treated", "never_treated"):
        raise SpecificationError("control_cohorts must be 'not_yet_treated' or 'never_treated'.")

    g = _first_treat_period(df[treatment], df[time], df[entity])
    df["__g"] = g.values
    never = df["__g"] == np.inf
    all_times = np.sort(df[time].unique())
    cohorts = sorted(s for s in df["__g"].unique() if np.isfinite(s))
    all_entities = df[entity].unique()
    # Clusters other than the unit: one cluster per unit, in all_entities order.
    cluster_of = None
    if cluster != entity:
        cluster_of = (df.groupby(entity)[cluster].first().reindex(all_entities)
                      .astype("category").cat.codes.to_numpy())

    rows = []
    import statsmodels.api as sm

    for gco in cohorts:
        gco = float(gco)
        # Base period: the last period before the cohort starts (R did's
        # varying base).  With consecutive periods this is g - 1; a panel that
        # skips g - 1 (biennial data, a missing year) uses the period before.
        earlier = all_times[all_times < gco]
        if len(earlier) == 0:
            continue
        pre = earlier.max()

        for t in all_times:
            if t < gco:
                continue

            if control_cohorts == "not_yet_treated":
                ctrl_mask = (df["__g"] > t) | never
            else:
                ctrl_mask = never

            sub = df[(((df["__g"] == gco) | ctrl_mask) & (df[time].isin([pre, t])))]
            if sub.empty:
                continue
            sub = sub.copy()

            if method == "dripw" and covariates:
                res = _cell_dripw(sub, y, entity, time, treatment,
                                  gco, t, pre, covariates, cluster, all_entities,
                                  cluster_of)
                rows.append(res)
            elif (reg_cell := _cell_reg_panel(sub, y, entity, time, gco, t, pre,
                                               all_entities, cluster_of)) is not None:
                rows.append(reg_cell)
            else:
                # method == "reg" on a cell where some unit lacks one of the two
                # periods: 2x2 OLS interaction on the stacked rows (no RIF).
                sub["__post"] = (sub[time] == t).astype(int)
                sub["__grp"] = (sub["__g"] == gco).astype(int)
                sub["__D"] = sub["__post"] * sub["__grp"]
                yv = sub[y].values.astype(float)
                Xv = np.column_stack([
                    np.ones(len(sub)),
                    sub["__post"].values,
                    sub["__grp"].values,
                    sub["__D"].values,
                ]).astype(float)
                fit = sm.OLS(yv, Xv).fit(cov_type="cluster", cov_kwds={"groups": sub[cluster].values})
                att = float(fit.params[3])
                se = float(fit.bse[3])
                p = float(2 * (1 - _norm.cdf(abs(att / se)))) if se > 0 else float("nan")
                n_treat = int(((sub["__g"] == gco) & (sub[time] == t)).sum())
                n_ctrl = int(len(sub) - n_treat)
                rows.append({
                    "cohort": int(gco), "time": int(t), "lead": int(t - gco),
                    "att": att, "se": se, "p_value": p,
                    "n_treat": n_treat, "n_control": n_ctrl,
                })

    gt = pd.DataFrame(rows)
    if gt.empty:
        raise DataError("No cohort x post-period cells found; check the treatment indicator.")

    # Drop NaN ATT rows (failed cells)
    gt = gt.dropna(subset=["att"])
    if gt.empty:
        raise DataError("All (g,t) cells produced NaN; check covariates and sample sizes.")

    gt = gt.sort_values(["cohort", "time"]).reset_index(drop=True)

    # ---- Overall ATT: R did::aggte(type="simple") ----
    # Every unit's cohort (0 = never treated), in the order of the RIFs.
    G_units = (df.groupby(entity)["__g"].first().reindex(all_entities)
               .replace(np.inf, 0).to_numpy(dtype=float))
    units = {"G": G_units, "cluster_of": cluster_of}
    K = len(gt)
    rif_matrix = pd.DataFrame(index=all_entities)
    for i, row in gt.iterrows():
        cell_rif = row.get("rif")
        if isinstance(cell_rif, pd.Series):
            rif_matrix[i] = cell_rif.reindex(all_entities).fillna(0.0)
    has_all_rifs = K > 0 and rif_matrix.shape[1] == K
    if has_all_rifs:
        overall, overall_se, _, _ = _aggregate_cs(gt, G_units, cluster_of, "simple")
    else:
        # Some cell has no RIF (a reg cell with a unit missing one of its two
        # periods): the point estimate still weights cells by cohort share, as
        # R does; the SE averages cell variances (an approximation).
        share = gt["cohort"].map(lambda g: float(np.mean(G_units == g))).to_numpy()
        overall = float(np.average(gt["att"], weights=share))
        overall_se = float(np.sqrt(np.average(gt["se"] ** 2, weights=share)))
    overall_p = float(2 * (1 - _norm.cdf(abs(overall / overall_se)))) if overall_se > 0 else float("nan")

    if cov_type == "HAC":
        assert lags is not None, "guaranteed non-None by validation above"
        overall_se = _staggered_hac_se(gt, rif_matrix, all_entities, overall_se, lags)
        overall_p = float(2 * (1 - _norm.cdf(abs(overall / overall_se)))) if overall_se > 0 else float("nan")

    if has_all_rifs:
        _, _, ev, _ = _aggregate_cs(gt, G_units, cluster_of, "dynamic")
        ev.insert(3, "n_cohort_periods",
                  ev["lead"].map(gt.groupby("lead").size()).astype(float))
    else:
        ev = (
            gt.groupby("lead")
            .apply(lambda d: pd.Series({
                "att": np.average(d["att"], weights=d["n_treat"]),
                "se": np.sqrt(np.average(d["se"] ** 2, weights=d["n_treat"])),
                "n_cohort_periods": len(d),
            }))
            .reset_index()
        )
        ev["p_value"] = 2 * (1 - _norm.cdf(np.abs(ev["att"] / ev["se"].replace(0, np.nan))))
    ev = ev.sort_values("lead").reset_index(drop=True)

    if bootstrap and bootstrap_reps > 0:
        rng = np.random.RandomState(legacy_int_seed(seed))
        entities_unique = df[entity].unique()
        n_entities = len(entities_unique)

        # Draw the full resample sequence in the parent so the deterministic
        # draw order is preserved regardless of how the reps are distributed
        # across workers.  Each worker receives its own pre-generated resample.
        boot_resamples = [
            rng.choice(entities_unique, size=n_entities, replace=True)
            for _ in range(bootstrap_reps)
        ]

        # Static, read-only inputs shared by every replication, packed once to
        # match the positional args of :func:`_one_bootstrap_rep` after
        # ``boot_entities``.
        parent_args = (
            df, entity, y, time, treatment, control_cohorts,
            all_times, method, covariates, cluster, entities_unique,
        )

        if parallel and bootstrap_reps >= _MIN_PARALLEL_ITEMS:
            with _cf.ProcessPoolExecutor() as ex:
                boot_atts_raw = list(ex.map(
                    _one_bootstrap_rep,
                    boot_resamples,
                    *[ [a] * bootstrap_reps for a in parent_args ],
                ))
        else:
            boot_atts_raw = [
                _one_bootstrap_rep(b, *parent_args) for b in boot_resamples
            ]

        boot_atts = [a for a in boot_atts_raw if a is not None]

        if boot_atts:
            # The bootstrap gives the standard error; the estimate stays the
            # one from the data (earlier versions reported the mean of the
            # bootstrap draws in its place).
            overall_se = float(np.std(boot_atts, ddof=1))
            overall_p = float(2 * (1 - _norm.cdf(abs(overall / overall_se)))) if overall_se > 0 else float("nan")

    return CsDiDResult(
        att_group_time=gt,
        event_study=ev,
        att=overall,
        att_se=overall_se,
        att_p=overall_p,
        cohorts=[int(c) for c in cohorts],
        n_periods=int(len(all_times)),
        n_obs=int(len(df)),
        control_cohorts=control_cohorts,
        method=method,
        units=units,
        summary_text="",
        call=call,
        cov_type=cov_type,
    )
