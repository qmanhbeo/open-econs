"""Verify the first-run workflows in a fresh, non-editable wheel install."""

from importlib.metadata import version
from math import isfinite
from pathlib import Path
from sysconfig import get_path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import verimetrics as vm


def main() -> None:
    installed_package = Path(get_path("purelib")).resolve() / "verimetrics"
    assert Path(vm.__file__).resolve().parent == installed_package, vm.__file__
    assert vm.__version__ == version("verimetrics")
    # PEP 561 marker, so type checkers use the package's inline hints.
    assert (installed_package / "py.typed").is_file(), "wheel is missing py.typed"

    rng = np.random.default_rng(7)
    x = rng.normal(size=120)
    data = pd.DataFrame({"x": x, "y": 0.8 * x + rng.normal(size=len(x))})
    result = vm.ols("y ~ x", data=data)
    table = result.tidy()
    assert set(table["term"]) == {"Intercept", "x"}
    assert np.isfinite(table[["estimate", "std_error"]].to_numpy()).all()
    with TemporaryDirectory() as temp:
        csv_path = Path(temp) / "coefficients.csv"
        result.export(str(csv_path))
        pd.testing.assert_frame_equal(pd.read_csv(csv_path), table, check_dtype=False)

    x = np.cumsum(rng.normal(size=120))
    series = pd.DataFrame({"x": x, "y": 0.8 * x + rng.normal(size=len(x))})
    model = vm.uecm_fit(series, outcome="y", exog="x", lags=1, order=1)
    assert isfinite(model.bounds_test(3).f_stat)
    print(f"verimetrics {vm.__version__}: OLS CSV export and ARDL bounds checks passed")


if __name__ == "__main__":
    main()
