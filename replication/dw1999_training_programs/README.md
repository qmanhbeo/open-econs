# Dehejia & Wahba (1999), Table 3, regression columns

*Causal Effects in Nonexperimental Studies: Reevaluating the Evaluation of
Training Programs*, Journal of the American Statistical Association 94(448),
1053-1062.

- **Code:** [replicate.py](replicate.py)
- **Results:** [results/tables.md](results/tables.md), and every number at full
  precision in [results/comparison.csv](results/comparison.csv)
- **Table for a paper:** [Table 3](results/table3.tex) built with `vm.etable`,
  in LaTeX

**This is a partial replication.** It covers the columns the paper argues
against: comparing trainees with survey respondents, with and without regression
controls. The propensity-score columns are not replicated (see below).

## Run it

With [uv](https://docs.astral.sh/uv/), which installs everything for you:

```bash
uv run replicate.py
```

Or with pip:

```bash
pip install "verimetrics>=2.0.2" pyreadr
python replicate.py
```

## How close is it?

11 of 12 published numbers match. The other is a standard error of 1154.6 that the
paper prints as 1,154.

**One specification was inferred.** The table note lists the controls as age, age
squared, education, no degree, black, Hispanic, and 1974 and 1975 earnings. That
reproduces the randomized-trial row. For the PSID-1 and CPS-1 rows it gives 218
(866) and 739 (547), far from the printed 731 (886) and 972 (550). Adding 1975
earnings squared reproduces both rows exactly, so the script uses it there. We
found this by trying specifications; the paper does not state it.

## Notes

- **Not replicated: the propensity-score columns.** With the specification we
  believe the paper uses, `vm.psm(..., estimand="att")` gives $552 for PSID-1 where
  the paper prints $1,691, and the common-support sample has 1,331 observations
  where the paper reports 1,255. The difference does not seem to come from
  verimetrics: Cameron and Trivedi, using Stata on the same data and specification,
  [get $560](https://cameron.econ.ucdavis.edu/mmabook/mma25p2matching.txt) with the
  same 57 controls and the same 1,331 observations.
- **Data:** the trial and CPS-1 files from
  [scunning1975/mixtape](https://github.com/scunning1975/mixtape), and PSID-1 from
  the R package [Ecdat](https://github.com/cran/Ecdat), downloaded from pinned
  commits and verified by checksum. They are not redistributed here. The PSID-2,
  PSID-3, CPS-2 and CPS-3 rows are not included.
