# Paper replications

Published papers, replicated with verimetrics. Each folder has one Python file
that downloads the data, runs the paper's regressions and compares every number
with the printed one. The results are committed, so you can read them without
running anything.

| Paper | What is replicated | Method | Result |
|---|---|---|---|
| [Acemoglu, Johnson & Robinson (2001)](ajr2001_colonial_origins/), *The Colonial Origins of Comparative Development* | Table 4, all 27 regressions | 2SLS, OLS | [112 numbers checked: 102 match, 8 more after the paper's coarser rounding, 2 differ by 0.01](ajr2001_colonial_origins/results/table4.md) |
