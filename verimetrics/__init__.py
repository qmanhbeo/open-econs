from __future__ import annotations

from ._version import __version__
from ._internal.errors import VcovTypeNotSupportedError
from .errors import (
    CollinearityError,
    CollinearityWarning,
    ConventionWarning,
    ConvergenceError,
    DataError,
    FewClustersWarning,
    NumericalWarning,
    VerimetricsError,
    RowsDroppedWarning,
    SpecificationError,
)
from .models.linear.ols import ols
from .models.linear.quantile import quantile_reg, QuantileResult
from .models.decomposition.oaxaca import oaxaca
from .models.discrete.logit import logit
from .models.discrete.probit import probit
from .models.discrete.mlogit import mlogit
from .models.limited.poisson import poisson
from .models.limited.ordered import ologit, oprobit
from .models.limited.tobit import tobit
from .models.limited.nbreg import nbreg
from .core.results import CountResult, OrderedResult, TobitResult, NegBinResult
from .models.linear.robust_reg import robust_reg, RobustRegResult
from .models.linear.fe import fe
from .models.linear.iv import iv
from .models.linear.abond import abond
from .models.linear.gmm import gmm, GMMResult
from .models.nonlinear.nls import nls, NLSResult
from .models.causal.did import did, event_study
from .models.causal.balance import balance
from .models.causal.did_cs import did_cs, CsDiDResult, AggteResult
from .models.causal.did_gardner import did_gardner, GardnerResult
from .models.causal.did_sa import did_sa, SaDiDResult
from .models.causal.cem import cem
from .models.causal.psm import psm
from .models.causal.sensitivity import rosenbaum_bounds
from .models.causal.rdd import density_test, rdd
from .models.causal.synth import synth, SynthResult
from .models.causal.placebo import placebo_space, placebo_time
from .core.panel_context import PanelContext
from .tables import etable, RegressionTable
from .inference import boottest, BootTestResult
from .models.timeseries import (
    TimeSeriesContext,
    adf,
    ardl_fit,
    ardl_select_order,
    arma,
    arima,
    bounds_test,
    dfgls,
    garch,
    granger_causality,
    instantaneous_causality,
    johansen_cointegration,
    kpss,
    pp,
    uecm_fit,
    var_fit,
    var_select_order,
    vec2var,
    vecm_fit,
    zivot_andrews,
)

reg = ols


__all__ = [
    "ols", "reg", "quantile_reg", "QuantileResult", "logit", "probit", "mlogit", "poisson", "CountResult", "ologit", "oprobit", "OrderedResult", "tobit", "TobitResult", "nbreg", "NegBinResult", "fe", "iv", "oaxaca",
    "did", "event_study", "balance", "abond", "did_cs", "density_test", "cem",
    "psm", "rdd", "rosenbaum_bounds", "gmm", "GMMResult",
    "nls", "NLSResult",
    "synth", "SynthResult", "AggteResult", "CsDiDResult", "did_gardner", "GardnerResult",
    "did_sa", "SaDiDResult",
    "placebo_space", "placebo_time",
    "robust_reg", "RobustRegResult", "VcovTypeNotSupportedError",
    "VerimetricsError", "SpecificationError", "DataError", "CollinearityError",
    "ConvergenceError", "RowsDroppedWarning", "CollinearityWarning",
    "ConventionWarning", "NumericalWarning", "FewClustersWarning",
    "PanelContext", "TimeSeriesContext", "__version__", "etable", "RegressionTable", "boottest", "BootTestResult",
    "adf", "pp", "kpss", "dfgls", "zivot_andrews",
    "garch", "arima", "arma",
    "var_fit", "var_select_order", "johansen_cointegration",
    "granger_causality", "instantaneous_causality",
    "vecm_fit", "vec2var",
    "ardl_fit", "uecm_fit", "ardl_select_order", "bounds_test",
]