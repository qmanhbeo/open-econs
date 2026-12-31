import pytest

from open_econs._internal.errors import (
    cluster_column_error,
    empty_data_error,
    missing_column_error,
    non_binary_error,
    rows_dropped_warning,
)


@pytest.mark.parametrize(
    "message, expected",
    [
        (str(missing_column_error("income", ["age", "education"])),
         ["income", "age", "education", "not found", "Available"]),
        (str(cluster_column_error("mycluster", ["a", "b"])), ["mycluster", "Available"]),
        (str(non_binary_error("female", [0, 1, 2])), ["female", "binary", "3"]),
        (str(empty_data_error(100)), ["0 rows", "100"]),
        (str(empty_data_error(100, dropped=25, cols=["age", "income"])), ["25", "age"]),
        (rows_dropped_warning(5, 100, ["age", "income"]), ["5", "100", "age"]),
    ],
    ids=["missing_column", "cluster_column", "non_binary", "empty", "empty_dropped",
         "rows_dropped"],
)
def test_error_messages(message, expected):
    for token in expected:
        assert token in message
