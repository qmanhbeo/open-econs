from datetime import datetime
from typing import Any

import pandas as pd

from verimetrics._internal.formula import prepare_data
from verimetrics._version import __version__
from verimetrics.core.panel_results import (
    FirstDifferenceResult,
    HausmanResult,
    RandomEffectsResult,
    _hausman_test,
    _panel_ols_result,
    _re_result_from_fit,
)
from verimetrics.core.results import OLSResult
from verimetrics.core.vcov import resolve_vcov, stamp_vcov
from verimetrics.errors import DataError, SpecificationError


_UNSET = object()  # sentinel to distinguish "not passed" from explicit None


class PanelContext:
    """A context that remembers panel structure (entity and time) for repeated estimation.

    Once created with ``entity`` and ``time`` columns, the panel methods
    (``pooled``, ``fe``, ``re``, ``diff``, ``driscoll_kraay``, ``hausman``)
    no longer need those columns re-specified on every call.  Cross-sectional
    estimators that do not need panel structure are also exposed as thin
    delegates (``ols``, ``logit``, ``probit``, ``did``, ``event_study``,
    ``balance``, ``gmm``) that forward the context's data and, where relevant,
    default ``cluster`` to the context's entity column.

    Panel HAC standard errors are exposed under two alias names that mean the
    same thing: ``"kernel"`` (the historical linearmodels spelling, used by
    :meth:`driscoll_kraay`) and ``"HAC"`` (this project's preferred spelling,
    matching ``ols``/``fe``/``nls``).  Both invoke the same period-aggregation
    Bartlett-kernel Newey-West estimator and produce identical results; see
    :meth:`driscoll_kraay` for the details and the equivalence proof in
    ``tests/test_panelcontext_hac.py``.

    Parameters
    ----------
    data : pd.DataFrame
        The working dataset.
    entity : str, optional
        Column name for the panel entity (unit) index.
    time : str, optional
        Column name for the panel time index.

    Examples
    --------
    >>> import verimetrics as vm
    >>> ctx = vm.PanelContext(df, entity="country", time="year")
    >>> fe = ctx.fe("y ~ x1 + x2")
    >>> re = ctx.re("y ~ x1 + x2")
    >>> h = ctx.hausman(fe, re)
    """

    def __init__(
        self,
        data: pd.DataFrame,
        entity: str | None = None,
        time: str | None = None,
    ) -> None:
        self._data = prepare_data(data)
        self._entity = entity
        self._time = time

    # ── internals ──────────────────────────────────────────────────

    def _panel_index(self, require: bool = True) -> pd.DataFrame:
        """Return the data with a (entity, time) MultiIndex set."""
        if self._entity is None or self._time is None:
            if require:
                raise SpecificationError(
                    "PanelContext requires entity= and time= to be set (at "
                    "construction or per-call) for this method."
                )
            return self._data
        pdf = self._data.set_index([self._entity, self._time])
        if pdf.index.duplicated().any():
            raise DataError(
                "Panel data contains duplicate (entity, time) pairs, which make "
                "the within / first-difference transforms unidentified. Drop or "
                "aggregate duplicates before estimating."
            )
        return pdf

    @staticmethod
    def _ensure_intercept(formula: str) -> str:
        """Return *formula* with an explicit intercept unless one is suppressed.

        Intercept detection splits the RHS into formula terms on the ``+``/``-``
        operators and looks for the literal tokens ``1`` (intercept present) and
        ``0`` (intercept suppressed).  This avoids the previous substring bug in
        which a regressor name containing a digit -- e.g. ``x1`` in
        ``"y ~ x1 + x2"`` -- was mistaken for the intercept term ``1`` and the
        intercept was silently dropped.
        """
        import re

        lhs, rhs = formula.split("~", 1)
        rhs = rhs.strip()
        # A term is the intercept indicator only when it is exactly "1" (intercept
        # present) or "0" (intercept suppressed) as a standalone token; digits
        # embedded in identifiers (x1, year2020, lag1, ...) are ignored.
        terms = [t.strip() for t in re.split(r"\s*[+\-]\s*", rhs)]
        if "1" in terms or "0" in terms:
            return formula
        return f"{lhs.strip()} ~ 1 + {rhs}"

    def _rhs(self, formula: str) -> str:
        return formula.split("~", 1)[1].strip()

    def _capture(self, **kwargs: Any) -> dict[str, Any]:
        kwargs["timestamp"] = str(datetime.now())
        kwargs["package_version"] = __version__
        return kwargs

    # ── estimators ─────────────────────────────────────────────────

    def pooled(
        self,
        formula: str,
        vcov: str | None = None,
        cluster: str | None = None,
        entity: str | None = None,
        time: str | None = None,
    ) -> Any:
        """Pooled OLS (constant coefficients across entities and time).

        Standard errors default to clustering on the panel entity when it is
        known (from the context or the ``entity`` argument), matching Stata's
        ``regress, vce(cluster id)`` for a pooled specification, and to HC1
        otherwise.  ``vcov`` takes the shared vocabulary of :func:`vm.ols`
        (``"iid"``, ``"HC0"``–``"HC3"``, ``"cluster"``); pass another
        ``cluster`` column to cluster on it instead.
        """
        from verimetrics.models.linear.ols import ols as _ols

        ent = entity if entity is not None else self._entity
        if cluster is None and ent is not None and (
            vcov is None or vcov.strip().lower() in ("cluster", "clustered", "crv1")
        ):
            cluster = ent
        return _ols(formula=formula, data=self._data, vcov=vcov, cluster=cluster)

    def driscoll_kraay(
        self,
        formula: str,
        vcov: str | None = None,
        lags: int | None = None,
        kernel: str | None = None,
    ) -> Any:
        """Pooled OLS with Driscoll-Kraay (panel HAC / Newey-West) SEs.

        Driscoll-Kraay is a panel HAC estimator, so ``vcov`` accepts only
        ``None`` or ``"HAC"`` (aliases ``"kernel"``, ``"driscoll-kraay"``);
        results report ``vcov_type == "HAC"``.

        The Driscoll-Kraay estimator is a period-aggregation (Arellano /
        Driscoll-Kraay) Bartlett-kernel Newey-West long-run variance: the score
        contributions ``x_it * e_it`` are summed *within* each time period across
        entities, then a Bartlett-kernel HAC is applied *across* periods. This is
        the same convention implemented by
        :func:`verimetrics.core.cov.newey_west_cov` (verified to agree to machine
        precision; see ``tests/test_panelcontext_hac.py``), so ``"HAC"`` here is
        genuinely the same computation as the project's own panel HAC -- not a
        second, divergent implementation.

        Parameters
        ----------
        vcov : {None, "HAC"}, default None
            Only the Driscoll-Kraay panel HAC is available here.
        lags : int, optional
            HAC bandwidth (maximum lag). Maps to linearmodels' ``bandwidth``.
            If omitted, linearmodels' rule-of-thumb ``floor(4 * (T / 100) ** (2 / 9))``
            is used, where ``T`` is the number of time periods. (Note: the
            project's own :func:`newey_west_cov` requires an explicit ``max_lags``
            and does not apply this default.)
        kernel : str, optional
            Kernel name forwarded to linearmodels -- ``"newey-west"``/``"bartlett"``,
            ``"quadratic-spectral"``/``"qs"``/``"andrews"``, or ``"parzen"``/``"gallant"``.
            Defaults to the Bartlett / Newey-West kernel.
        """
        from linearmodels.panel import PooledOLS

        vcov_token = resolve_vcov(
            vcov, estimator="PanelContext.driscoll_kraay()", robust=None,
            default="HAC", accepted={"HAC"},
            extra={"kernel": "HAC", "driscoll-kraay": "HAC"},
        )
        pdf = self._panel_index(require=True)
        re_formula = self._ensure_intercept(formula)
        call = self._capture(
            formula=formula, method="driscoll_kraay",
            entity=self._entity, time=self._time,
            vcov=vcov_token, lags=lags, kernel=kernel,
        )
        cov_config: dict[str, Any] = {"cov_type": "kernel"}
        if lags is not None:
            cov_config["bandwidth"] = int(lags)
        if kernel is not None:
            cov_config["kernel"] = kernel
        fit = PooledOLS.from_formula(re_formula, pdf).fit(**cov_config)
        return stamp_vcov(_panel_ols_result(
            OLSResult, formula, self._rhs(re_formula), fit, "driscoll-kraay", call,
        ), vcov_token)

    def fe(
        self,
        formula: str,
        vcov: str | None = None,
        cluster: str | None = None,
        entity: str | object = _UNSET,
        time: str | object | None = _UNSET,
        **kwargs: Any,
    ) -> Any:
        """Fixed-effects (within) estimator using absorbed entity/time dummies.

        Same ``vcov`` vocabulary and defaults as :func:`vm.fe`: clustered on
        the entity when it is known, HC1 otherwise.  Other keywords
        (``weights``, ``collinear``, ...) go to :func:`vm.fe`.
        """
        from verimetrics.models.linear.fe import fe as _fe
        from typing import cast

        ent = cast("str | None", self._entity if entity is _UNSET else entity)
        tm = cast("str | None", self._time if time is _UNSET else time)
        if ent is None and tm is None:
            raise SpecificationError(
                "fe() requires entity/time either in PanelContext or as arguments."
            )
        return _fe(
            formula=formula, data=self._data, entity=ent, time=tm,
            vcov=vcov, cluster=cluster, **kwargs,
        )

    def re(
        self,
        formula: str,
        vcov: str | None = None,
    ) -> RandomEffectsResult:
        """Random-effects (GLS) estimator with Swamy-Arora variance components.

        ``vcov`` defaults to ``"iid"`` (Stata ``xtreg, re``), the one panel
        estimator whose robust default is not yet checked against Stata; see
        FUTURE_WORK.  Also ``"robust"``, ``"cluster"`` (on the entity) and
        ``"HAC"`` (linearmodels' kernel estimator).
        """
        wants_cluster = vcov is not None and vcov.strip().lower() in (
            "cluster", "clustered", "crv1",
        )
        vcov_token = resolve_vcov(
            vcov, estimator="PanelContext.re()", robust="robust", default="iid",
            accepted={"iid", "robust", "cluster", "HAC"},
            cluster=self._entity if wants_cluster else None,
        )
        lm_cov = {"iid": "unadjusted", "robust": "robust", "cluster": "clustered",
                  "HAC": "kernel"}[vcov_token]
        from linearmodels.panel import RandomEffects

        pdf = self._panel_index(require=True)
        re_formula = self._ensure_intercept(formula)
        call = self._capture(
            formula=formula, method="random_effects",
            entity=self._entity, time=self._time, vcov=vcov_token,
        )
        fit_kwargs: dict[str, Any] = {"cov_type": lm_cov}
        if lm_cov == "clustered":
            fit_kwargs["cluster_entity"] = True
        fit = RandomEffects.from_formula(re_formula, pdf).fit(**fit_kwargs)
        return stamp_vcov(
            _re_result_from_fit(formula, self._rhs(re_formula), fit, lm_cov, call),
            vcov_token,
        )

    def diff(self, formula: str) -> FirstDifferenceResult:
        """First-difference estimator (removes time-invariant unobserved effects)."""
        from linearmodels.panel import FirstDifferenceOLS

        pdf = self._panel_index(require=True)
        call = self._capture(
            formula=formula, method="first_difference",
            entity=self._entity, time=self._time,
        )
        fit = FirstDifferenceOLS.from_formula(formula, pdf).fit()
        return _panel_ols_result(
            FirstDifferenceResult, formula, self._rhs(formula), fit,
            "nonrobust", call,
        )

    def hausman(
        self,
        fe_result: Any,
        re_result: Any,
        alpha: float = 0.05,
    ) -> HausmanResult:
        """Hausman test of FE vs RE consistency."""
        return _hausman_test(fe_result, re_result, alpha=alpha)

    def abond(
        self,
        formula: str,
        lags: int = 1,
        max_iv_lag: int | None = None,
        step: str = "two-step",
        exogenous: list[str] | None = None,
        entity: str | None = None,
        time: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Arellano-Bond dynamic panel estimator.

        Other keywords (``collapse``, ``vcov``, ``gmm_lags``, ...) go to
        :func:`verimetrics.abond`.
        """
        from verimetrics.models.linear.abond import abond as _abond

        ent = entity if entity is not None else self._entity
        tm = time if time is not None else self._time
        if ent is None or tm is None:
            raise SpecificationError(
                "abond() requires entity/time either in PanelContext or as arguments."
            )
        return _abond(
            formula=formula, data=self._data, entity=ent, time=tm,
            lags=lags, max_iv_lag=max_iv_lag, step=step, exogenous=exogenous, **kwargs,
        )

    # ── delegation to the cross-sectional estimators ───────────────

    def _entity_cluster(self, vcov: str | None, cluster: str | None) -> str | None:
        """Cluster on the context's entity unless told otherwise."""
        if cluster is None and self._entity is not None and (
            vcov is None or vcov.strip().lower() in ("cluster", "clustered", "crv1")
        ):
            return self._entity
        return cluster

    def gmm(
        self,
        formula: str,
        *,
        step: str = "two-step",
        vcov: str | None = None,
        cluster: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Linear GMM on the panel, clustered on the entity by default.

        Forwards to :func:`verimetrics.gmm` with the context's data.  Unless
        ``cluster=`` or a non-cluster ``vcov=`` is given, the standard errors
        cluster on the context's entity.  For dynamic panels with lagged
        dependent variables see :meth:`abond`.
        """
        from verimetrics.models.linear.gmm import gmm as _gmm

        return _gmm(
            formula=formula, data=self._data, step=step,
            vcov=vcov, cluster=self._entity_cluster(vcov, cluster), **kwargs,
        )

    def did(
        self, formula: str, treatment: str, post: str,
        cluster: str | None = None, vcov: str | None = None,
    ) -> Any:
        """Two-way (static) DiD, clustered on the entity by default.

        Forwards to :func:`verimetrics.did` with the context's data.
        """
        from verimetrics.models.causal.did import did as _did

        return _did(formula=formula, data=self._data, treatment=treatment, post=post,
                    cluster=self._entity_cluster(vcov, cluster), vcov=vcov)

    def event_study(
        self, formula: str, treatment: str, post: str,
        cluster: str | None = None, vcov: str | None = None, omitted_period: int = -1,
    ) -> Any:
        """Event-study (leads/lags) DiD, clustered on the entity by default.

        Forwards to :func:`verimetrics.event_study` with the context's data.
        """
        from verimetrics.models.causal.did import event_study as _event_study

        return _event_study(formula=formula, data=self._data, treatment=treatment, post=post,
                            cluster=self._entity_cluster(vcov, cluster), vcov=vcov,
                            omitted_period=omitted_period)

    def balance(self, treatment: str, covariates: list[str] | None = None) -> pd.DataFrame:
        """Covariate balance table for ``treatment`` on the panel data. Delegates to :func:`verimetrics.balance`."""
        from verimetrics.models.causal.balance import balance as _balance

        return _balance(self._data, treatment=treatment, covariates=covariates)

    def __repr__(self) -> str:
        head = f"PanelContext ({self._data.shape[0]} rows, {self._data.shape[1]} cols)"
        if self._entity is not None and self._time is not None:
            head += f" [entity={self._entity!r}, time={self._time!r}]"
        return head
