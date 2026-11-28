# MFPT until M = 0.01 over the (a, b) grid: 96x96, v = 1000, N = 16

The (a, b) grid of `../2026-11-12_ab-grid-96x96_v1000_N16_tau0.01/`, with the MFPT in place of the mass analysis:

- grid 96x96
- v = 1000
- N = 16 evenly spaced (`N_LIST = [0, 6, 12, .., 90]`)
- d_tube = 0
- the centred initial condition (`center_init_cond=True`, the default of the MFPT drivers)
- (a, b) in {0.1, 1, 10, 100}^2
- MFPT until 1% of the mass remains (M = 0.01). The MFPT until T = 4 (the 11-12 horizon) is in the CSV too.

The sister run at N = 8 is `../2026-11-28_mfpt-ab-grid-96x96_v1000_N8/`. Its README describes the current scheme and the spectral scheme in full; this one gives the N = 16 numbers.

![MFPT until M = 0.01](heatmap_mfpt_m0.01_96x96_v1000_N16.png)

## Result

MFPT until M = 0.01, with t_stop under it (the time at which M first falls to 0.01):

| a \ b | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|
| 0.1 | 0.237492<br>t_stop 0.87205 | 0.237492<br>0.87205 | 0.237491<br>0.87205 | 0.237487<br>0.87202 |
| 1 | 0.239666<br>0.88383 | 0.239666<br>0.88382 | 0.239661<br>0.88380 | 0.239614<br>0.88353 |
| 10 | 0.262233<br>1.00425 | 0.262228<br>1.00422 | 0.262178<br>1.00394 | 0.261693<br>1.00121 |
| 100 | 0.580789<br>2.60844 | 0.580715<br>2.60807 | 0.579978<br>2.60435 | 0.572730<br>2.56783 |

- The MFPT rises with a, from 0.2375 at a = 0.1 to 0.5808 at a = 100.
- It hardly depends on b. Its spread over b within a row is 5.1e-6, 5.2e-5, 5.4e-4 and 8.1e-3 for a = 0.1, 1, 10 and 100. In every row the MFPT falls slightly as b grows.
- t_stop is 0.872 to 2.608, that is 37.5 to 112.2 million steps of dT = 2.324e-8.
- At every pair the stopping step k* has M ≤ 0.01 < M one step earlier, and the flux out over [0, t_stop] is 0.99000. The MFPT is the time-stepper's sum, not divided by 0.99.
- Until T = 4 the MFPT is 0.2479 to 0.6087, 4.4% to 4.9% above the M = 0.01 value. At T = 4 the mass left is 1.3e-10 to 8.1e-4.

### N = 16 against N = 8

![N = 8 and N = 16](heatmap_mfpt_m0.01_N8_vs_N16_96x96_v1000.png)

`heatmap_mfpt_m0.01_N8_vs_N16_96x96_v1000.png` (`scripts/heatmap_mfpt_N8_vs_N16.py`) puts the two maps on one colour scale. The MFPT at N = 16 is above N = 8 at every pair, and the gap grows about tenfold per decade of a:

| a | MFPT at N = 16 over N = 8, minus 1 |
|---|---|
| 0.1 | 0.05% |
| 1 | 0.50% |
| 10 | 5.1% |
| 100 | 59% – 60% |

## Preliminary: agreement with the current scheme

These are the checks of the N = 8 README, run at N = 16 by `scripts/validate_mfpt.py`. The time-stepper's own drivers ran against both spectral forms. The table gives the agreeing significant digits, −log10 of the relative difference, minimum over the 16 pairs, with the largest relative difference in brackets.

**v = 1000, 32x32, 48x48 and 64x64, every (a, b)** (`validation/mfpt_spectral_vs_time_stepper_v1000_32_48_64.csv`). N = 16 evenly spaced on each grid (`N_LIST = 0, G/16, ..`); the time basis is over T = 0.5.

| G | time-stepper steps, mass basis | power, mass basis | power, time basis | k* equal (power) | eigen, both bases | cond(V) |
|---|---|---|---|---|---|---|
| 32 | 0.46 – 5.51 million | 9.71 (2.0e-10) | 10.77 (1.7e-11) | 16 of 16 | 0.0 | 3.6e20 – 3.2e23 |
| 48 | 2.33 – 14.86 million | 9.01 (9.8e-10) | 9.82 (1.5e-10) | 16 of 16 | 0.0 | 1.3e21 – 1.2e24 |
| 64 | 7.39 – 33.00 million | 8.76 (1.7e-9) | 9.43 (3.7e-10) | 16 of 16 | 0.0 | 4.1e21 – 1.7e24 |

- **The power form agrees to 8.76 digits or more** in both bases on every grid, against the 7 asked for. Its k* and `sim_time` equal the time-stepper's at all 48 points.
- The gap grows with the time-stepper's step count, as at N = 8. N = 16 takes more steps at a = 100 (33 million at 64x64, against 16 million at N = 8), and its gap is larger there.
- **The eigen form fails at v = 1000.** No digit agrees at any point, and its k* is wrong at all 48.

**v = 1, 32x32, every (a, b)** (`validation/mfpt_spectral_vs_time_stepper_v1_32.csv`). Here cond(V) is 1.8e3 to 5.0e5, and the time-stepper takes 0.46 to 61.8 million steps:

| form | mass basis | time basis | k* equal |
|---|---|---|---|
| power | 8.87 (1.3e-9) | 10.31 (4.9e-11) | 16 of 16 |
| eigen | 8.85 (1.4e-9) | 7.30 (5.0e-8) | 16 of 16 |

As at N = 8, the eigen form's closed form is right where V is well conditioned. At v = 1000 the power form is the one to use.

**v = 1000, 96x96, over T = 0.05** (`validation/mfpt_spectral_vs_time_stepper_v1000_96_T0.05.csv`). The production grid, 2,151,419 steps for (0.1, 100), (100, 0.1) and (10, 10). The power form agrees to 9.85, 9.87 and 9.81 digits. The eigen form returns −4.3e-9, −1.4e-7 and 2.2e-8 for MFPTs of 3.4e-4 to 5.9e-4 (cond(V) 3.2e22 to 9.3e24).

## Cost

Production ran on one core with nothing else running (`run_mfpt_96.py 1`).

- **Per pair, power form:** 0.18 – 0.21 s. That splits into 0.16 s to build the reduced operator (477 orbits for the 10657 state entries), 0.013 s for the mass basis and 0.002 s for the time basis.
- **Per pair, eigen form:** 0.08 s more.
- **All 16 pairs:** 5.9 s, including 1.6 s of numba warm-up.

The reduced operator is smaller than at N = 8 (762 orbits), so N = 16 runs faster.

The time-stepper would need k* + 1 = 37.5 to 112.2 million steps per pair. At the rate of the 96x96 check (6,650 steps/s, with nothing else running), that is 1 h 34 min to 4 h 41 min per pair, about 39 h for the grid.

In the validation, the time-stepper took more than the power form by these factors (median per pair, both bases):

| G | factor |
|---|---|
| 32 | 1,800 |
| 48 | 10,500 |
| 64 | 29,000 |

The validation's time-stepper runs took 10 h 31 min of core time in all. Their elapsed times were:

| run | workers | elapsed |
|---|---|---|
| 32/48/64 | 5 | 1 h 58 min |
| 96x96 | 3 | 5 min 27 s |
| v = 1 | 5 | 12 min |

All wall times, per job and in total, are in `wall_times.md` (one row per timed call in `wall_times.csv`), and the run logs are in `logs/`.

## Files

| file | content |
|---|---|
| `mfpt_96x96_v1000_N16.csv` | per pair: `mfpt`, `t_stop`, `k_star`, M at k* and k* − 1, `mass_out_by_flux`; the eigen form's `mfpt_eigen`, `t_stop_eigen`, `k_star_eigen` and `cond_V`; the MFPT until T = 4 (`mfpt_by_time_T4`, `K_T4`, `mass_at_T4`, `mass_out_by_flux_T4`); `dT`, `n_state`, `n_reduced`, `invariance_residual`, `mass_growth`; wall times |
| `heatmap_mfpt_m0.01_96x96_v1000_N16.png`, `.pdf` | the MFPT map, t_stop in each cell |
| `heatmap_mfpt_m0.01_N8_vs_N16_96x96_v1000.png`, `.pdf` | N = 8 and N = 16 side by side, one colour scale |
| `validation/mfpt_spectral_vs_time_stepper_v1000_32_48_64.csv` | v = 1000 check: per (G, a, b), the time-stepper, power and eigen MFPT in both bases, relative differences, digits, k* of each, cond(V), wall times |
| `validation/mfpt_spectral_vs_time_stepper_v1_32.csv` | the same at v = 1, 32x32 |
| `validation/mfpt_spectral_vs_time_stepper_v1000_96_T0.05.csv` | the 96x96 check over T = 0.05 |
| `validation/time_stepper_mfpt_*.csv` | the raw time-stepper runs (`validate_mfpt.py` reuses them if present) |
| `wall_times.md`, `wall_times.csv` | the wall-time log |
| `logs/` | the printed output of `validate_mfpt.py` and `run_mfpt_96.py` |
| `scripts/run_mfpt_96.py` | the production grid |
| `scripts/validate_mfpt.py` | the checks against the time-stepper |
| `scripts/heatmap_mfpt.py`, `scripts/heatmap_mfpt_N8_vs_N16.py` | the maps |
| `scripts/log_walltimes.py` | writes `wall_times.md` and `wall_times.csv` |

## Reproduce

From the repository root:

    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/run_mfpt_96.py          # [WORKERS], default 1
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/heatmap_mfpt.py
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/heatmap_mfpt_N8_vs_N16.py   # needs the N = 8 CSV
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py v1000 5  # about 2 h on 5 workers
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py 96 3     # about 6 min
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py v1 5     # about 12 min
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/log_walltimes.py

`validate_mfpt.py` reuses the raw time-stepper runs in `validation/time_stepper_mfpt_*.csv`; delete them to run the time-stepper again.
