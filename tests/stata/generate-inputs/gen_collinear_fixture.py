"""Generate the collinear-design fixture data (tests/stata/fixtures/inputs/df_collinear.csv).

DGP: a 40 x 5 firm-year panel.
  x1, x2 ~ N(0, 1), rounded to 4 decimals so sums stay exact in the CSV
  x3  = x1 + x2            (exact linear combination)
  x1d = x1                 (duplicated regressor)
  z   = firm-level constant (absorbed by firm fixed effects)
  y   = 1 + 0.5 x1 - 0.3 x2 + 0.2 z + firm effect + e
"""

from pathlib import Path

import numpy as np
import pandas as pd

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "inputs"

rng = np.random.default_rng(20270101)
n_firm, n_year = 40, 5
firm = np.repeat(np.arange(1, n_firm + 1), n_year)
year = np.tile(np.arange(2001, 2001 + n_year), n_firm)
x1 = np.round(rng.normal(size=firm.size), 4)
x2 = np.round(rng.normal(size=firm.size), 4)
z = np.round(rng.normal(size=n_firm), 4)[firm - 1]
alpha = rng.normal(size=n_firm)[firm - 1]
y = 1 + 0.5 * x1 - 0.3 * x2 + 0.2 * z + alpha + rng.normal(size=firm.size)

df = pd.DataFrame({
    "firm": firm, "year": year, "y": np.round(y, 6),
    "x1": x1, "x2": x2, "x3": np.round(x1 + x2, 4), "x1d": x1, "z": z,
})
df.to_csv(FIXTURES_DIR / "df_collinear.csv", index=False)
