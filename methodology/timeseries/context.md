# Time ordering in TimeSeriesContext

Lag-based estimators treat row order as time order. Setting a pandas index
does not sort it, and the VAR and ARDL methods previously read the context's
data frame directly. As a result, a shuffled input could change an estimated
statistic even when the caller supplied a time column.

When a time column is configured, the context checks that it exists and that
its values are nonmissing and unique. It sorts context rows by increasing
time before passing them to the estimator. The original frame is untouched.
Selecting a table of named columns sorts the whole row before selecting
columns, so outcomes and regressors stay aligned. Parse date strings as
datetimes before fitting if their text order differs from calendar order.

With no time column, context methods use the current row order. Series,
arrays, and data frames supplied directly to a method use the caller's order.
The frequency is informational. The context neither inserts missing periods
nor changes the spacing or lag convention of the wrapped estimator.
