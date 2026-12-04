# MFPT until M = 0.01 over the (a, b) grid: 96x96, v = 1000, N = 16

The (a, b) grid of `../2026-11-12_ab-grid-96x96_v1000_N16_tau0.01/`, with the MFPT in place of the mass analysis:

- grid 96x96
- v = 1000
- N = 16 evenly spaced (`N_LIST = [0, 6, 12, .., 90]`)
- d_tube = 0
- the centred initial condition (`center_init_cond=True`, the default of the MFPT drivers)
- (a, b) in {0.1, 1, 10, 100, 1000, 10^4}^2, 36 pairs
- MFPT until 1% of the mass remains (M = 0.01). The MFPT until T = 4 (the 11-12 horizon) is in the CSV too.

The grid was first run over (a, b) in {0.1, 1, 10, 100}^2 (2026-11-28) and extended to a, b = 10^4 on 2026-12-03. The extension reran all 36 pairs; the 16 original pairs came out bit for bit as before in every column but the wall times. The checks in "Preliminary" cover the original 16 pairs; the new pairs have their own in "Accuracy at a, b = 1000 and 10^4".

The sister run at N = 8 is `../2026-11-28_mfpt-ab-grid-96x96_v1000_N8/`. Its README describes the current scheme and the spectral scheme in full; this one gives the N = 16 numbers.

![MFPT until M = 0.01](heatmap_mfpt_m0.01_96x96_v1000_N16.png)

The colour is on a log scale: the MFPT spans five decades.

## Result

MFPT until M = 0.01, with t_stop under it (the time at which M first falls to 0.01):

| a \ b | 0.1 | 1 | 10 | 100 | 1000 | 10^4 |
|---|---|---|---|---|---|---|
| 0.1 | 0.237492<br>t_stop 0.87205 | 0.237492<br>0.87205 | 0.237491<br>0.87205 | 0.237487<br>0.87202 | 0.237448<br>0.87180 | 0.237319<br>0.87108 |
| 1 | 0.239666<br>0.88383 | 0.239666<br>0.88382 | 0.239661<br>0.88380 | 0.239614<br>0.88353 | 0.239222<br>0.88125 | 0.237926<br>0.87409 |
| 10 | 0.262233<br>1.0042 | 0.262228<br>1.0042 | 0.262178<br>1.0039 | 0.261693<br>1.0012 | 0.257586<br>0.97817 | 0.244108<br>0.90469 |
| 100 | 0.580789<br>2.6084 | 0.580715<br>2.6081 | 0.579978<br>2.6044 | 0.572730<br>2.5678 | 0.511532<br>2.2586 | 0.317982<br>1.2704 |
| 1000 | 24.4764<br>119.26 | 24.4712<br>119.24 | 24.4193<br>118.98 | 23.9069<br>116.48 | 19.4394<br>94.681 | 3.97025<br>19.157 |
| 10^4 | 12040<br>58745 | 12039<br>58739 | 12026<br>58674 | 11894<br>58030 | 10661<br>52012 | 3847.1<br>18769 |

- The MFPT rises with a, from 0.2375 at a = 0.1 to 0.5808 at a = 100, 24.48 at a = 1000 and about 12,040 at a = 10^4 (at b = 0.1).
- For b ≤ 100 it depends little on b. Its spread over b ≤ 100 within a row is 5.1e-6, 5.2e-5, 5.4e-4, 8.1e-3, 0.57 and 146 for a = 0.1 to 10^4 (2.3% and 1.2% of the row's value for the last two).
- At b = 1000 and 10^4 the MFPT falls markedly wherever a is large. From b = 0.1 to b = 10^4 it falls by 0.07%, 0.7%, 6.9%, 45%, 84% and 68% for a = 0.1 to 10^4. In every row it falls monotonically as b grows.
- t_stop is 0.871 to 58,745, that is 37.5 million to 2.53 trillion steps of dT = 2.324e-8.
- At every pair the stopping step k* has M ≤ 0.01 < M one step earlier. The flux out over [0, t_stop] is 0.99000 to within 1.1e-7 for a ≤ 1000, and 0.98993 to 0.98998 at a = 10^4, where round-off leaves 1.8e-5 to 7.5e-5 of the mass unaccounted for (`flux_closure`). The MFPT is the time-stepper's sum, not divided by 0.99.
- Until T = 4: for a ≤ 100 (t_stop < 4) the MFPT until T = 4 is 4.4% to 5.1% above the M = 0.01 value, with 1.2e-10 to 8.1e-4 of the mass left at T = 4. For a ≥ 1000, t_stop is 19 to 58,745, so the sum to T = 4 leaves out most of the mass (0.39 to 0.9997 left at T = 4) and says little about the MFPT.
- **At a ≥ 100 the MFPT is not converged in the grid.** It changes by 15% to 44% (a = 100) between 64x64 and 96x96. At a = 1000 and 10^4 the 64x64 value is 2.6 to 2.9 times the 96x96 one. See "Grid dependence" below. This holds for the original a = 100 row as much as for the new rows.

### N = 16 against N = 8

![N = 8 and N = 16](heatmap_mfpt_m0.01_N8_vs_N16_96x96_v1000.png)

`heatmap_mfpt_m0.01_N8_vs_N16_96x96_v1000.png` (`scripts/heatmap_mfpt_N8_vs_N16.py`) puts the two maps on one log colour scale. The MFPT at N = 16 is above N = 8 at every pair. For b ≤ 100 the gap grows about tenfold per decade of a up to a = 100, then much faster; large b narrows it:

| a | N = 16 over N = 8, b ≤ 100 | b = 1000 | b = 10^4 |
|---|---|---|---|
| 0.1 | 1.0005 | 1.0004 | 1.0001 |
| 1 | 1.0050 – 1.0051 | 1.0041 | 1.0014 |
| 10 | 1.051 – 1.052 | 1.042 | 1.014 |
| 100 | 1.585 – 1.596 | 1.498 | 1.166 |
| 1000 | 14.7 – 14.9 | 13.3 | 5.5 |
| 10^4 | 842 – 847 | 798 | 475 |

Both runs are on 96x96, and at a ≥ 100 neither is grid-converged (see "Grid dependence"), so the ratios at a ≥ 100 belong to this grid. The N = 16 values change faster with G than the N = 8 ones, so a finer grid would likely shrink the ratios.

## Preliminary: agreement with the current scheme

These checks were run on the original 16 pairs, (a, b) in {0.1, 1, 10, 100}^2 (`AB_VAL` in `validate_mfpt.py`); the pairs with a or b ≥ 1000 are checked in the next section.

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

## Accuracy at a, b = 1000 and 10^4

The 20 new pairs raise three questions. Does the power form still match the time-stepper? Does its round-off stay small over up to 2.53 trillion steps (22,500 times the a ≤ 100 count)? And is the grid fine enough? The first is answered where the time-stepper can be run, and the second is answered. The third is not.

### Against the time-stepper

`validate_mfpt.py ext` (`validation/mfpt_spectral_vs_time_stepper_v1000_ext.csv`) ran the time-stepper's own drivers on the 20 pairs with a or b ≥ 1000, as in the v = 1000 check above. The mass basis ran on 32x32 only where it takes at most 2e8 steps (`MASS_STEP_CAP`). That leaves out (1000, b ≤ 1000), at 0.76 to 0.91 billion steps (3 to 3.6 h each), and every a = 10^4 pair, at 70 to 152 billion steps (12 to 25 days each). Those 11 pairs have the time basis only.

| check | pairs | time-stepper steps | power form: digits (largest relative difference) | k* equal |
|---|---|---|---|---|
| mass basis (M = 0.01), 32x32 | the 8 with a ≤ 100, and (1000, 10^4) | 0.46 – 178.5 million | 8.32 (4.8e-9) | 8 of 9 |
| time basis, T = 0.5, 32x32 | all 20 | 265,607 | 10.79 (1.6e-11) | |
| time basis, T = 0.5, 48x48 | all 20 | 1,344,637 | 9.83 (1.5e-10) | |
| time basis, T = 0.05, 96x96 | (10^4, 0.1), (0.1, 10^4), (10^4, 10^4) | 2,151,419 | 9.77 (1.7e-10) | |

- **The power form agrees with the time-stepper to 8.3 digits or more at every point checked**, with a and b up to 10^4. For the 8 pairs with a ≤ 100 it agrees to 9.91 digits or more, with k* equal.
- **At (1000, 10^4) k* differs by one step**: the power form stops at 178,516,329 and the time-stepper at 178,516,330. This is a round-off tie, not a disagreement. The power form's M(k*) is below 0.01 by only 5.8e-9 relative, and the two computations differ by about that much there (MFPT difference 4.8e-9, ulp change 4.6e-9). The extra step adds about 1.3e-9 of the MFPT.
- The time basis on 96x96 checks the operator on the production grid at three corners of the new range, including (10^4, 0.1) and (10^4, 10^4).
- The ulp change at 32x32 (`ulp_spread_mass_power`, see "Round-off") is 0.67 to 2.9 times the measured difference. So the ulp check measures the power form's error fairly.
- The eigen form fails as before: no correct digit at most points, 1.3 at best.
- **No time-stepper check reaches the step counts of the a = 10^4 row on 96x96** (0.8 to 2.5 trillion steps). There the accuracy rests on the round-off measures below.

The time-stepper runs took 1 h 24 min of core time, 39 min elapsed on 4 workers.

### Round-off

At a = 10^4 the slowest decay per step, 1 − beta, is about 1.8e-12 (ln 100 / k*). The sum rests on a matrix whose top eigenvalue is that close to 1, raised to powers of up to 2.5e12, and round-off in P_s of relative size eps = 2.2e-16 shifts 1 − beta by about 1e-4 of itself. Two measures on the production grid:

- **ulp check** (`validate_mfpt.py ulp`, `validation/mfpt_power_ulp_perturbation_96.csv`). Each entry of P_s was multiplied by (1 + eps u), u uniform on [−1, 1], in 8 draws, and the MFPT recomputed. The largest relative change, as digits (minimum over b):

  | a | 0.1 | 1 | 10 | 100 | 1000 | 10^4 |
  |---|---|---|---|---|---|---|
  | digits | 9.75 | 9.74 | 9.65 | 9.10 | 7.25 | 4.29 |
  | largest change | 1.8e-10 | 1.8e-10 | 2.2e-10 | 7.9e-10 | 5.7e-8 | 5.1e-5 |

  k* does not move at a ≤ 100. It moves by up to 146 of 5.1 billion steps at a = 1000, and by up to 64 million of 2.5 trillion (2.5e-5) at a = 10^4.
- **Flux closure** 1 − M(k*) − `mass_out_by_flux` (`flux_closure` in the CSV). It is at most 1.3e-9 in size for a ≤ 100, 1.3e-8 to 1.1e-7 at a = 1000 and 1.8e-5 to 7.5e-5 at a = 10^4: the same order as the ulp change.

So as values of the discrete scheme, the N = 16 MFPTs are good to 9 digits for a ≤ 100 and 7 digits at a = 1000. **At a = 10^4 they are good to about 4 digits** (relative error of order 5e-5), which is why the table shows them to 5 digits. The time-stepper, stepping 2.5e12 times in double precision, would likely be limited the same way, if it could be run (12 years per pair, below).

### Grid dependence

`validate_mfpt.py grids` (`validation/mfpt_power_grid_dependence.csv`) ran the power form at G = 32, 48, 64 and 96 for all 36 pairs, with N = 16 tubes at the same angles on each grid (`N_LIST = 0, G/16, ..`). At b = 0.1:

| a | G = 32 | 48 | 64 | 96 | 64 over 96 | local exponent p, MFPT ~ G^−p (32→48, 48→64, 64→96) |
|---|---|---|---|---|---|---|
| 0.1 | 0.234578 | 0.235881 | 0.236644 | 0.237492 | −0.4% | −0.01, −0.01, −0.01 |
| 1 | 0.240953 | 0.240172 | 0.239882 | 0.239666 | +0.1% | 0.01, 0.00, 0.00 |
| 10 | 0.312442 | 0.286414 | 0.274123 | 0.262233 | +4.5% | 0.21, 0.15, 0.11 |
| 100 | 2.16504 | 1.17355 | 0.839044 | 0.580789 | +44.5% | 1.51, 1.17, 0.91 |
| 1000 | 351.661 | 134.224 | 65.6546 | 24.4764 | +168% | 2.38, 2.49, 2.43 |
| 10^4 | 58780.6 | 51098.9 | 31136.4 | 12040.3 | +159% | 0.35, 1.72, 2.34 |

- For a ≤ 1 the grid changes the MFPT by 0.4% or less from 64 to 96; at a = 10 by 4.5%, less with each refinement.
- At a = 100 it changes by 44%. The exponent falls (1.51, 1.17, 0.91), so it may be converging, but 96x96 is far from converged. This row was in the first run.
- **At a = 1000 the MFPT falls as G^−2.4 over the whole range, with no sign of levelling off; at a = 10^4 the exponent grows toward the same value.** The values in these rows are the scheme's answer on 96x96, not a grid-converged MFPT. A finer grid would give smaller values, by an amount these four grids cannot bound.
- Other b behave alike. Over all b the change from 64 to 96 is 15% to 44% at a = 100, and the 64x64 value is 2.66 to 2.71 times the 96x96 one at a = 1000 and 2.59 to 2.91 times at a = 10^4.

The grid dependence is much stronger than at N = 8 (G^−0.86 at a = 1000). The cause was not looked into.

## Cost

Production ran on one core with no other run of this study (`run_mfpt_96.py 1`, 2026-12-03).

- **Per pair, power form:** 0.17 – 0.20 s. That splits into 0.16 s to build the reduced operator (477 orbits for the 10657 state entries), 0.013 – 0.023 s for the mass basis and 0.0015 – 0.018 s for the time basis. The mass basis takes 0.022 s for 2.5 trillion steps against 0.013 s for 37.5 million.
- **Per pair, eigen form:** 0.08 s more.
- **All 36 pairs:** 11.0 s, including 1.6 s of numba warm-up. (The first run, 16 pairs, took 5.9 s.)

The reduced operator is smaller than at N = 8 (762 orbits), so N = 16 runs faster.

The time-stepper would need k* + 1 = 37.5 million to 2.53 trillion steps per pair. At the rate of the 96x96 check (6,650 steps/s, with nothing else running), that is 1 h 34 min per pair at a = 0.1 and up to 12 years per pair at a = 10^4: about 63 years for the grid, against 11 s for the power form.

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
| `mfpt_96x96_v1000_N16.csv` | per pair: `mfpt`, `t_stop`, `k_star`, M at k* and k* − 1, `mass_out_by_flux`, `flux_closure`; the eigen form's `mfpt_eigen`, `t_stop_eigen`, `k_star_eigen` and `cond_V`; the MFPT until T = 4 (`mfpt_by_time_T4`, `K_T4`, `mass_at_T4`, `mass_out_by_flux_T4`); `dT`, `n_state`, `n_reduced`, `invariance_residual`, `mass_growth`; wall times |
| `heatmap_mfpt_m0.01_96x96_v1000_N16.png`, `.pdf` | the MFPT map (log colour scale), t_stop in each cell |
| `heatmap_mfpt_m0.01_N8_vs_N16_96x96_v1000.png`, `.pdf` | N = 8 and N = 16 side by side, one log colour scale |
| `validation/mfpt_spectral_vs_time_stepper_v1000_32_48_64.csv` | v = 1000 check: per (G, a, b), the time-stepper, power and eigen MFPT in both bases, relative differences, digits, k* of each, cond(V), wall times |
| `validation/mfpt_spectral_vs_time_stepper_v1_32.csv` | the same at v = 1, 32x32 |
| `validation/mfpt_spectral_vs_time_stepper_v1000_96_T0.05.csv` | the 96x96 check over T = 0.05 |
| `validation/mfpt_spectral_vs_time_stepper_v1000_ext.csv` | the check of the 20 pairs with a or b ≥ 1000: per (G, a, b), as the v = 1000 check, with the ulp change at 32x32 (`ulp_spread_mass_power`) and whether the mass basis was run (`mass_basis_run`) |
| `validation/mfpt_power_ulp_perturbation_96.csv` | the ulp check on the production grid: per pair, `mfpt`, `k_star`, `flux_closure`, `ulp_spread`, `digits_ulp`, the k* range of the draws |
| `validation/mfpt_power_grid_dependence.csv` | the power form's MFPT at G = 32, 48, 64 and 96, per pair, with `mfpt_over_G96` |
| `validation/time_stepper_mfpt_*.csv` | the raw time-stepper runs (`validate_mfpt.py` reuses them if present) |
| `wall_times.md`, `wall_times.csv` | the wall-time log |
| `logs/` | the printed output of `validate_mfpt.py` (`validate_mfpt.log` for the first run's checks, `validate_mfpt_ext.log` for ulp, grids and ext) and `run_mfpt_96.py` |
| `scripts/run_mfpt_96.py` | the production grid |
| `scripts/validate_mfpt.py` | the checks against the time-stepper, the ulp check and the grid dependence |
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
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py ulp 4    # about 10 s
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py grids 4  # about 5 s
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py ext 4    # about 40 min on 4 workers
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/log_walltimes.py

`validate_mfpt.py` reuses the raw time-stepper runs in `validation/time_stepper_mfpt_*.csv`; delete them to run the time-stepper again.
