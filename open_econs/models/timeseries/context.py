from __future__ import annotations

import numpy as np
from typing import Any

import pandas as pd

from open_econs.models.timeseries.arima import arma, arima
from open_econs.models.timeseries.garch import garch
from open_econs.models.timeseries.unitroot import (
    adf,
    dfgls,
    kpss,
    pp,
    zivot_andrews,
)
from open_econs.models.timeseries.ardl import (
    ardl_fit,
    ardl_select_order,
    uecm_fit,
)
from open_econs.models.timeseries.var import (
    johansen_cointegration,
    var_fit,
    var_select_order,
    vecm_fit,
)


class TimeSeriesContext:
    """A context that remembers time-series structure for repeated estimation.

    This is the time-series analogue of :class:`open_econs.PanelContext`.  Just
    as ``tsset`` in Stata records the time index, frequency and lag-operator
    conventions for a dataset, a ``TimeSeriesContext`` stores the ``time``
    column, the panel/observation frequency, and keeps the working ``data`` so
    that subsequent calls to :meth:`garch`, :meth:`adf`, :meth:`pp`, :meth:`arima`,
    etc. do not need to re-specify the series each time.

    Parameters
    ----------
    data : pd.DataFrame
        The working dataset (one column is the series of interest).
    time : str, optional
        Column used to sort data selected from the context in ascending order.
        It must exist and contain unique, nonmissing time values.  Parse date
        strings before constructing the context so dates sort chronologically.
        With no time column, the context uses the input row order.  Series,
        arrays, or data frames passed directly to a method keep their own order.
    freq : str, optional
        Pandas-style frequency string (e.g. ``"D"``, ``"M"``, ``"Q"``, ``"Y"``)
        recording the sampling frequency / lag-operator convention.  Informational
        only. The context does not enforce a frequency, fill gaps, or resample.

    Examples
    --------
    >>> import open_econs as oe
    >>> ctx = oe.TimeSeriesContext(df, time="date")
    >>> g = ctx.garch("y", p=1, q=1)
    >>> a = ctx.adf("y")
    >>> m = ctx.arima("y", order=(1, 0, 1))
    """

    def __init__(
        self,
        data: pd.DataFrame,
        time: str | None = None,
        freq: str | None = None,
    ) -> None:
        self._data = data
        self._time = time
        self._freq = freq

    # ── internals ──────────────────────────────────────────────────

    def _ordered_data(self) -> pd.DataFrame:
        """Return context data in time order without modifying the input."""
        if self._time is None:
            return self._data
        if self._time not in self._data.columns:
            raise KeyError(f"Time column {self._time!r} not found in the context data.")

        times = self._data[self._time]
        if not isinstance(times, pd.Series):
            raise ValueError(f"Time column {self._time!r} must identify a single column.")
        if times.isna().any():
            raise ValueError(f"Time column {self._time!r} has missing values.")
        if not times.is_unique:
            raise ValueError(f"Time column {self._time!r} has duplicate values.")
        if times.is_monotonic_increasing:
            return self._data
        # Use row positions even if the index shares the time column's name.
        return self._data.iloc[times.argsort(kind="stable").to_numpy()]

    def _series(self, y: str | pd.Series | np.ndarray) -> pd.Series:
        """Resolve a column name or an explicitly ordered series."""
        if isinstance(y, str):
            if y not in self._data.columns:
                raise KeyError(f"Column {y!r} not found in the context data.")
            series = self._ordered_data()[y].astype(float)
            return series.reset_index(drop=True) if self._time is not None else series
        if isinstance(y, pd.Series):
            return y.astype(float).reset_index(drop=True)
        if isinstance(y, np.ndarray):
            return pd.Series(y).astype(float)
        raise TypeError("y must be a column name, Series, or ndarray")

    def _matrix(
        self, columns: str | list[str] | pd.DataFrame | np.ndarray
    ) -> pd.DataFrame | np.ndarray:
        """Order selected context columns, and pass explicit data through."""
        if isinstance(columns, str):
            columns = [columns]
        if isinstance(columns, list):
            return self._ordered_data()[columns].astype(float)
        return columns

    def _capture(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("time", self._time)
        kwargs.setdefault("freq", self._freq)
        return kwargs

    # ── estimators ─────────────────────────────────────────────────

    def garch(self, y: str | pd.Series | np.ndarray, **kwargs: Any) -> Any:
        """Fit a GARCH-family volatility model on a series.  See :func:`open_econs.garch`."""
        return garch(self._series(y), **kwargs)

    def adf(self, y: str | pd.Series | np.ndarray, **kwargs: Any) -> Any:
        """Augmented Dickey-Fuller test.  See :func:`open_econs.adf`."""
        return adf(self._series(y), **kwargs)

    def pp(self, y: str | pd.Series | np.ndarray, **kwargs: Any) -> Any:
        """Phillips-Perron test.  See :func:`open_econs.pp`."""
        return pp(self._series(y), **kwargs)

    def kpss(self, y: str | pd.Series | np.ndarray, **kwargs: Any) -> Any:
        """KPSS stationarity test.  See :func:`open_econs.kpss`."""
        return kpss(self._series(y), **kwargs)

    def dfgls(self, y: str | pd.Series | np.ndarray, **kwargs: Any) -> Any:
        """DF-GLS (ERS) unit-root test.  See :func:`open_econs.dfgls`."""
        return dfgls(self._series(y), **kwargs)

    def zivot_andrews(self, y: str | pd.Series | np.ndarray, **kwargs: Any) -> Any:
        """Zivot-Andrews structural-break unit-root test.  See :func:`open_econs.zivot_andrews`."""
        return zivot_andrews(self._series(y), **kwargs)

    def arima(
        self, y: str | pd.Series | np.ndarray, **kwargs: Any
    ) -> Any:
        """ARIMA model.  See :func:`open_econs.arima`."""
        return arima(self._series(y), **kwargs)

    def arma(self, y: str | pd.Series | np.ndarray, **kwargs: Any) -> Any:
        """ARMA model.  See :func:`open_econs.arma`."""
        return arma(self._series(y), **kwargs)

    def var_fit(self, columns: str | list[str] | pd.DataFrame | np.ndarray, **kwargs: Any) -> Any:
        """Fit a VAR model.  See :func:`open_econs.var_fit`."""
        return var_fit(self._matrix(columns), **kwargs)

    def var_select_order(
        self, columns: str | list[str] | pd.DataFrame | np.ndarray, **kwargs: Any
    ) -> Any:
        """Select VAR lag order.  See :func:`open_econs.var_select_order`."""
        return var_select_order(self._matrix(columns), **kwargs)

    def johansen_cointegration(
        self, columns: str | list[str] | pd.DataFrame | np.ndarray, **kwargs: Any
    ) -> Any:
        """Johansen cointegration test.  See :func:`open_econs.johansen_cointegration`."""
        return johansen_cointegration(self._matrix(columns), **kwargs)

    def vecm_fit(self, columns: str | list[str] | pd.DataFrame | np.ndarray, **kwargs: Any) -> Any:
        """Fit a VECM.  See :func:`open_econs.vecm_fit`."""
        return vecm_fit(self._matrix(columns), **kwargs)

    def ardl_fit(self, y: str, **kwargs: Any) -> Any:
        """Fit an ARDL(p, q1, ..., qk) model.  See :func:`open_econs.ardl_fit`."""
        return ardl_fit(self._ordered_data(), y, **kwargs)

    def uecm_fit(self, y: str, **kwargs: Any) -> Any:
        """Fit the UECM (error-correction) form of an ARDL.  See :func:`open_econs.uecm_fit`."""
        return uecm_fit(self._ordered_data(), y, **kwargs)

    def ardl_select_order(self, y: str, **kwargs: Any) -> Any:
        """Select ARDL order by IC.  See :func:`open_econs.ardl_select_order`."""
        return ardl_select_order(self._ordered_data(), y, **kwargs)

    def __repr__(self) -> str:
        head = f"TimeSeriesContext ({self._data.shape[0]} rows, {self._data.shape[1]} cols)"
        if self._time is not None:
            head += f" [time={self._time!r}"
            if self._freq is not None:
                head += f", freq={self._freq!r}"
            head += "]"
        return head
