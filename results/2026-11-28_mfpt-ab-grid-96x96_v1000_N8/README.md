# MFPT until M = 0.01 over the (a, b) grid: 96x96, v = 1000, N = 8

The (a, b) grid of `../2026-11-12_ab-grid-96x96_v1000_N8_tau0.01/`, with the MFPT in place of the mass analysis:

- grid 96x96
- v = 1000
- N = 8 evenly spaced (`N_LIST = [0, 12, 24, 36, 48, 60, 72, 84]`)
- d_tube = 0
- the centred initial condition (`center_init_cond=True`, the default of the MFPT drivers)
- (a, b) in {0.1, 1, 10, 100}^2
- MFPT until 1% of the mass remains (M = 0.01). The MFPT until T = 4 (the 11-12 horizon) is in the CSV too.

The sister run at N = 16 is `../2026-11-28_mfpt-ab-grid-96x96_v1000_N16/`, which also has the N = 8 and N = 16 maps side by side.

![MFPT until M = 0.01](heatmap_mfpt_m0.01_96x96_v1000_N8.png)

## Result

MFPT until M = 0.01, with t_stop under it (the time at which M first falls to 0.01):

| a \ b | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|
| 0.1 | 0.237372<br>t_stop 0.87140 | 0.237372<br>0.87140 | 0.237371<br>0.87140 | 0.237369<br>0.87139 |
| 1 | 0.238455<br>0.87727 | 0.238455<br>0.87727 | 0.238452<br>0.87726 | 0.238429<br>0.87712 |
| 10 | 0.249357<br>0.93587 | 0.249354<br>0.93586 | 0.249331<br>0.93573 | 0.249100<br>0.93440 |
| 100 | 0.363869<br>1.52510 | 0.363845<br>1.52498 | 0.363611<br>1.52376 | 0.361307<br>1.51170 |

- The MFPT rises with a, from 0.2374 at a = 0.1 to 0.3639 at a = 100.
- It hardly depends on b. Its spread over b within a row is 2.6e-6, 2.6e-5, 2.6e-4 and 2.6e-3 for a = 0.1, 1, 10 and 100: it grows tenfold with each decade of a. In every row the MFPT falls slightly as b grows.
- t_stop follows the MFPT: 0.871 to 1.525, that is 37.5 to 65.6 million steps of dT = 2.324e-8.
- At every pair the stopping step k* has M ≤ 0.01 < M one step earlier, and the flux out over [0, t_stop] is 0.99000 (`mass_out_by_flux`). The MFPT is the time-stepper's sum, the integral of t J(t) dt up to t_stop, not divided by 0.99.
- Until T = 4 (`mfpt_by_time_T4`) the MFPT is 0.2478 to 0.3823, 4.4% to 5.1% above the M = 0.01 value. At T = 4 the mass left is 1.2e-10 to 4.0e-6.

## The current scheme

`mfpt_comp_functions.comp_mfpt_by_mass_loss` steps the solver from the initial state x_0. At step k it takes J_k, the net current out of the domain, from the state x_k before advancing it, and adds

    MFPT += k dT * J_k * dT.

It stops after the first step k* with M(x_k*) ≤ 0.01 and reports `sim_time` = (k* + 1) dT, so

    MFPT = dT^2 * sum_{k=0..k*} k J_k.

`comp_mfpt_by_time` is the same sum over k < K = floor(T / dT).

## The spectral scheme

`src/intracellular_transport/computational_tools/mfpt_spectral.py`, class `MFPTEngine`.

It uses the operator of the modal mass analysis: `mass_analysis_modal.build_reduced_operator`, the solver's one-step map x_{k+1} = P_s x_k on the orbits of the grid's symmetry (762 orbits for the 9889 state entries at N = 8). On that basis the current out is J_k = c · x_k and the mass is M_k = w · x_k. The weights c are taken from the solver's own stepper (`comp_DL_AL_kp1_2step` on each orbit indicator). So the current scheme's sum is

    MFPT(K) = dT^2 * sum_{k<K} k c · P_s^k x_0,

and the module evaluates it in two ways.

**Power form** (`mfpt_by_mass`, `mfpt_by_time`). This is the method used for the results. It works with exact powers of P_s, doubling with the row vectors g_m = c sum_{k<m} P^k and h_m = c sum_{k<m} k P^k:

    g_2m = g_m + g_m P^m,    h_2m = h_m + (h_m + m g_m) P^m,

and a block of m steps starting at step K0 adds (K0 g_m + h_m) · P^K0 x_0. That is about 2 log2 K matrix products, against K solver steps. P_s, x_0 and c are entrywise nonnegative (checked), so every sum adds nonnegative terms and nothing cancels, whatever the eigenvectors' conditioning. k* is found by a doubling and then binary search on M_k = w · P^k x_0. That is exact because M is nonincreasing: w P_s ≤ w holds entrywise up to 5.5e-16 relative (`mass_growth`, checked against 1e-12).

**Eigen form** (`modal_mfpt_by_mass`, `modal_mfpt_by_time`). This is the modal expansion of the M(t) analysis applied to J. With P_s = V diag(beta) V^-1 and delta = 1 − beta = −dT mu:

    sum_{k<K} k beta^k = beta [(1 − beta^K) − K beta^(K−1) delta] / delta^2.

The closed form is exact, but its amplitudes V^-1 x_0 and c V carry round-off of order eps · cond(V).

## Preliminary: agreement with the current scheme

`scripts/validate_mfpt.py` ran the time-stepper's own drivers (`comp_mfpt_by_mass_loss` with threshold 0.01, and `comp_mfpt_by_time`) against both forms. The table gives the agreeing significant digits, −log10 of the relative difference, minimum over the 16 pairs.

**v = 1000, 32x32, 48x48 and 64x64, every (a, b)** (`validation/mfpt_spectral_vs_time_stepper_v1000_32_48_64.csv`). N = 8 evenly spaced on each grid (`N_LIST = 0, G/8, ..`); the time basis is over T = 0.5.

| G | time-stepper steps, mass basis | power, mass basis | power, time basis | k* equal (power) | eigen, both bases | cond(V) |
|---|---|---|---|---|---|---|
| 32 | 0.46 – 1.52 million | 10.33 (4.6e-11) | 10.89 (1.3e-11) | 16 of 16 | 0.0 | 1.8e20 – 7.2e23 |
| 48 | 2.33 – 5.85 million | 9.65 (2.2e-10) | 10.08 (8.3e-11) | 16 of 16 | 0.0 | 6.3e20 – 8.5e23 |
| 64 | 7.38 – 15.71 million | 9.26 (5.5e-10) | 9.62 (2.4e-10) | 16 of 16 | 0.0 | 2.0e21 – 1.5e24 |

The largest relative difference is in brackets.

- **The power form agrees to 9.26 digits or more** in both bases on every grid, against the 7 asked for. Its k* and `sim_time` equal the time-stepper's at all 48 points.
- The gap grows with the number of steps the time-stepper takes, from 4.6e-11 at 32x32 to 5.5e-10 at 64x64 for the mass basis. That is consistent with the time-stepper's own round-off growing with its step count, as traced at N = 4 in 11-08, but it was not traced step by step here.
- **The eigen form fails at v = 1000.** No digit agrees at any point, in either basis, and its k* is wrong at all 48. cond(V) is 1.8e20 to 1.5e24, so its amplitudes are round-off.

**v = 1, 32x32, every (a, b)** (`validation/mfpt_spectral_vs_time_stepper_v1_32.csv`). Here cond(V) is 1.9e3 to 2.5e5:

| form | mass basis | time basis | k* equal |
|---|---|---|---|
| power | 8.93 (1.2e-9) | 10.48 (3.3e-11) | 16 of 16 |
| eigen | 8.95 (1.1e-9) | 8.73 (1.9e-9) | 16 of 16 |

These are minimum digits, with the largest relative difference in brackets. The time-stepper takes 0.46 to 11.6 million steps here.

So the eigen form's closed form is right; at v = 1000 it is lost only to the conditioning of V. This answers the preliminary question. The modal machinery of the M(t) analysis computes the MFPT correctly, and fast, where the modal mass analysis itself is usable (v = 1). At v = 1000 the same reduced operator must be used through its powers, as the 11-12 power engine does for M(t), and that agrees with the current scheme to 9 digits or more.

**v = 1000, 96x96, over T = 0.05** (`validation/mfpt_spectral_vs_time_stepper_v1000_96_T0.05.csv`). This is the production grid, over the window of the 11-12 time-stepper check: 2,151,419 steps for (0.1, 100), (100, 0.1) and (10, 10). The power form agrees to 10.51, 10.52 and 10.37 digits. The eigen form returns −3.1e-7, −1.6e-5 and −2.7e-6 for MFPTs of 4.5e-4 to 5.9e-4 (cond(V) 1.0e22 to 9.0e24).

`tests/test_mfpt_spectral.py` holds the same comparison to 1e-9 on 12x12 to 16x16 grids. It also covers unequal tubes, an off-centre seed and d_tube = 0.05.

## Cost

Production ran on one core with nothing else running (`run_mfpt_96.py 1`).

- **Per pair, power form:** 0.34 – 0.38 s. That splits into 0.28 s to build the reduced operator, 0.05 s for the mass basis and 0.007 s for the time basis.
- **Per pair, eigen form:** 0.29 s more.
- **All 16 pairs:** 11.8 s, including 1.6 s of numba warm-up.

The time-stepper would need k* + 1 = 37.5 to 65.6 million steps per pair. At the rate of the 96x96 check (4,500 steps/s, with 8 runs on the machine), that is 2 h 18 min to 4 h 02 min per pair, about 45 h for the grid. That is why the time-stepper was run on the production grid only over T = 0.05.

In the validation, the time-stepper took more than the power form by these factors (median per pair, both bases):

| G | factor |
|---|---|
| 32 | 2,400 |
| 48 | 7,400 |
| 64 | 16,000 |

The time-stepper's cost per pair grows as G^6: the number of steps grows as G^4 (dT ~ G^-4), and each step costs as G^2. The power form's cost is set by the size of the reduced operator and log2 k*. The validation's time-stepper runs (v = 1000 and v = 1) took 9 h 25 min of core time in all. Their elapsed times were 1 h 45 min for 32/48/64 on 5 workers and 8 min for 96x96 on 3.

All wall times, per job and in total, are in `wall_times.md` (one row per timed call in `wall_times.csv`), and the run logs are in `logs/`.

## Files

| file | content |
|---|---|
| `mfpt_96x96_v1000_N8.csv` | per pair: `mfpt`, `t_stop`, `k_star`, M at k* and k* − 1, `mass_out_by_flux`; the eigen form's `mfpt_eigen`, `t_stop_eigen`, `k_star_eigen` and `cond_V`; the MFPT until T = 4 (`mfpt_by_time_T4`, `K_T4`, `mass_at_T4`, `mass_out_by_flux_T4`); `dT`, `n_state`, `n_reduced`, `invariance_residual`, `mass_growth`; wall times |
| `heatmap_mfpt_m0.01_96x96_v1000_N8.png`, `.pdf` | the MFPT map, t_stop in each cell |
| `validation/mfpt_spectral_vs_time_stepper_v1000_32_48_64.csv` | v = 1000 check: per (G, a, b), the time-stepper, power and eigen MFPT in both bases, relative differences, digits, k* of each, cond(V), wall times |
| `validation/mfpt_spectral_vs_time_stepper_v1_32.csv` | the same at v = 1, 32x32 |
| `validation/mfpt_spectral_vs_time_stepper_v1000_96_T0.05.csv` | the 96x96 check over T = 0.05 |
| `validation/time_stepper_mfpt_*.csv` | the raw time-stepper runs (`validate_mfpt.py` reuses them if present) |
| `wall_times.md`, `wall_times.csv` | the wall-time log |
| `logs/` | the printed output of `validate_mfpt.py` and `run_mfpt_96.py` |
| `scripts/run_mfpt_96.py` | the production grid |
| `scripts/validate_mfpt.py` | the checks against the time-stepper |
| `scripts/heatmap_mfpt.py` | the map |
| `scripts/log_walltimes.py` | writes `wall_times.md` and `wall_times.csv` |

## Reproduce

From the repository root:

    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N8/scripts/run_mfpt_96.py          # [WORKERS], default 1
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N8/scripts/heatmap_mfpt.py
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N8/scripts/validate_mfpt.py v1000 5  # about 1 h 45 min on 5 workers
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N8/scripts/validate_mfpt.py 96 3     # about 8 min
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N8/scripts/validate_mfpt.py v1 5
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N8/scripts/log_walltimes.py
    June-2026/.venv/bin/python tests/test_mfpt_spectral.py

`validate_mfpt.py` reuses the raw time-stepper runs in `validation/time_stepper_mfpt_*.csv`; delete them to run the time-stepper again.
