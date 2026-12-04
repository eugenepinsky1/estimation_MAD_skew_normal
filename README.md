# Robust estimation of the skew-normal distribution from MADs about the quartiles

Code, data and simulation output for

> E. Pinsky, *Robust Estimation of the Skew-Normal Distribution from Mean Absolute
> Deviations about the Quartiles*, *Mathematics* (MDPI), revised version, 2026.

This is **release v2.1** (second revision). It contains everything in v2.0 and adds
four scripts for the second revision: `th_mono3.py` (closed-form derivative of the
winsorized shape function and its monotonicity check on the whole interval,
Proposition 2(c),(d)), `mdpde_init.py` (starting values of the MDPDE, Section 7.4,
Table 12), `cov2.py` (interval lengths and unbounded intervals, Table S3) and
`mk_r2tables.py` (writes Tables 12 and S3). Their results are in
`results/r2_*.json`. Tables 6, 19 and A1-A5 of the first revision are now
Tables S1, S2 and S4-S8 of the Supplementary Materials.

## Estimators

| Name in paper | Function (`snlib.py`) | Notes |
|---|---|---|
| Q-MAD | `qmad_fit(y)` | MADs about the sample quartiles, triangular solution |
| WQ-MAD | `wqmad_fit(y, c=1.2)` | deviations capped at `c` IQRs; `c = 1.2` is the minimax choice |
| QM | `qm_fit(y)` | quartile matching (Bowley skewness) |
| MoM | `mom_fit(y)` | method of moments |
| LM | `lm_fit(y)` | L-moments |
| MLE | `ml_fit(y)` | L-BFGS-B from four starts, `|alpha| <= 100` |
| Scr+MLE | `screen_ml_fit(y)` | MLE after removing points outside Tukey's outer fences |
| MDPDE | `mdpde_fit(y, beta=0.5)` | minimum density power divergence (Basu et al., 1998) |

Each returns `(m, s, alpha, delta)`. `alpha = +-inf` (`delta = +-1`) is the
half-normal boundary; a degenerate sample (zero IQR or zero MAD) returns NaNs.

```python
import numpy as np
from scipy.stats import skewnorm
import snlib as S

y = skewnorm.rvs(3, loc=1, scale=2, size=500, random_state=1)
print(S.qmad_fit(y))
print(S.wqmad_fit(y))        # c = 1.2
print(S.mdpde_fit(y))
```

## Reproducing the paper

```sh
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` runs every step in order and writes the LaTeX tables and PDF figures
of the paper to `output/tables` and `output/figures`. It takes about 4-5 hours on two cores, most of it in
`sim.py main`; `python3 sim.py reverse` can be run in parallel as a second worker.

| Script | Paper |
|---|---|
| `c0_derivation.py` | Proposition 1(c): closed form of c0 (SymPy) |
| `th_mono.py`, `th_mono2.py` | Propositions 1-2: monotonicity verification, range of kappa-tilde |
| `th_main.py` | asymptotic variances, influence functions, bias curves, sign thresholds, boundary, plug-in system |
| `th_cfine.py` | Section 5: minimax choice of c |
| `alpha0.py` | Theorem 2: alpha = 0 |
| `sim.py` | Section 7: main grid, outlier distance, overlapping contamination, random number of outliers |
| `mis.py`, `cov.py`, `plug_sim.py`, `shapes.py` | misspecification, coverage, plug-in, shape measures |
| `ais_rep.py` | Section 8: AIS application |
| `analyze.py` | `results/sim_summary.json` and `simulation_results.csv` |
| `mk_tables.py`, `mk_simtables.py`, `figs.py` | LaTeX tables and figures |

## Reproducibility details

* Versions: Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2 (`results/versions.json`).
* Seeds: every configuration uses `20261127 + crc32(name)` (`sim.seed_of`).
* Outliers: the number is fixed at `round(eps * n)`; they replace the first
  observations of an i.i.d. sample. The `random_count` experiment uses Binomial(n, eps).
* Per-replicate estimates: `results/raw/<configuration>.npz` (array `est[replicate, method, (m, s, alpha, delta, W1)]`).
* `simulation_results.csv`: one row per configuration and method, with bias, RMSE,
  wrong-sign rate, boundary frequency, mean W1 and its Monte Carlo SE, and the paired
  difference in W1 with respect to WQ-MAD and its paired Monte Carlo SE.

## Data

`ais_sn.csv` is the dataset `ais` of the R package
[`sn`](https://cran.r-project.org/package=sn), version 2.1.3 (Australian Institute
of Sport; Telford and Cunningham, 1991), with its original row numbers in column
`row`. The decimal-point scenarios use rows 189 and 126 (and 182, 138).

## Licence

MIT (see `LICENSE`).
