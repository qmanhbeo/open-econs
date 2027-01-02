55 published numbers checked: **55 match** at the printed precision, 0 differ (marked ✗).

Each cell is **verimetrics** above the published value, with standard errors in parentheses.

## Lee (2008), Table II: effect of winning election t (4th-order polynomial)

| | (1) | (2) | (3) | (4) | (5) | (6) | (7) | (8) |
|---|---|---|---|---|---|---|---|---|
| Victory, election t | **0.077**<br>0.077 | **0.078**<br>0.078 | **0.077**<br>0.077 | **0.077**<br>0.077 | **0.078**<br>0.078 | **0.081**<br>0.081 | **0.079**<br>0.079 | **-0.002**<br>-0.002 |
| Dem. vote share, t-1 |  | **0.293**<br>0.293 |  |  | **0.298**<br>0.298 |  |  |  |
| Dem. win, t-1 |  | **-0.017**<br>-0.017 |  |  | **-0.006**<br>-0.006 |  | **-0.175**<br>-0.175 | **0.240**<br>0.240 |
| Dem. political experience |  |  | **-0.001**<br>-0.001 |  | **-0.000**<br>0.000 |  | **-0.002**<br>-0.002 | **0.002**<br>0.002 |
| Opp. political experience |  |  | **0.001**<br>0.001 |  | **-0.000**<br>0.000 |  | **-0.008**<br>-0.008 | **0.011**<br>0.011 |
| Dem. electoral experience |  |  |  | **-0.001**<br>-0.001 | **-0.003**<br>-0.003 |  | **-0.003**<br>-0.003 | **0.000**<br>0.000 |
| Opp. electoral experience |  |  |  | **0.001**<br>0.001 | **0.003**<br>0.003 |  | **0.011**<br>0.011 | **-0.011**<br>-0.011 |

## Imbens-Kalyanaraman (2010), Table 1: local linear RD on Lee's data

| | h | Estimate (s.e.) |
|---|---|---|
| IK bandwidth, h_opt | **0.3005**<br>0.3005 | **0.0801 (0.0083)**<br>0.0801 (0.0083) |
| IK without regularization (h = 0.3042, given) |  | **0.0802 (0.0082)**<br>0.0802 (0.0082) |
| IK, density by normal kernel (h = 0.3004, given) |  | **0.0801 (0.0083)**<br>0.0801 (0.0083) |
| IK, separate cubics for m3 (h = 0.2847, given) |  | **0.0795 (0.0085)**<br>0.0795 (0.0085) |
| IK, homoskedastic variance (h = 0.3006, given) |  | **0.0801 (0.0083)**<br>0.0801 (0.0083) |
| DesJardins-McCall (h = 0.3105, given) |  | **0.0804 (0.0081)**<br>0.0804 (0.0081) |
| Ludwig-Miller cross-validation (h = 0.3250, given) |  | **0.0810 (0.0080)**<br>0.0810 (0.0080) |
| Global linear |  | **0.1182 (0.0056)**<br>0.1182 (0.0056) |
| Global quadratic |  | **0.0519 (0.0080)**<br>0.0519 (0.0080) |
| Global cubic |  | **0.1115 (0.0105)**<br>0.1115 (0.0105) |
| Global quartic |  | **0.0766 (0.0131)**<br>0.0766 (0.0131) |
| Global quintic |  | **0.0433 (0.0157)**<br>0.0433 (0.0157) |

Lee's Table II: least squares with a 4th-order polynomial in the margin, all terms interacted with victory; N = 6,558. Column (6) regresses the residual of next vote share on all covariates; (7) the change in vote share since t-1; (8) the vote share in t-1 (a placebo). Lee's standard errors are clustered by state, district and decade, which the public data cannot reproduce, so only estimates are compared.

Imbens-Kalyanaraman's Table 1: local linear regression on each side with a triangular kernel and Eicker-Huber-White standard errors (`vcov="HC0"`). Only the first bandwidth is computed by verimetrics (`bandwidth_select="ik"`); the others come from selectors verimetrics does not have, so the printed bandwidth is passed in. Global polynomials are fitted separately on each side with homoskedastic errors. The uniform-kernel row is not reproduced.
