"""MFPT until 1% of the mass remains, over the 96x96 (a, b) grid at v = 1000, N = 16.

    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/run_mfpt_96.py [WORKERS]

Setup as in 2026-11-12_ab-grid-96x96_v1000_N16_tau0.01: 96x96, v = 1000, N = 16
evenly spaced (N_LIST = 0, 6, .., 90), d_tube = 0, centred initial condition,
with (a, b) in {0.1, 1, 10, 100, 1000, 10000}^2 (36 pairs; the 11-12 grid stopped at 100).

Per pair, from computational_tools.mfpt_spectral.MFPTEngine (the solver's
one-step operator on the symmetry-reduced state, as in the 11-12 power engine):

  * MFPT until M <= 0.01 with the conventions of comp_mfpt_by_mass_loss: k* is
    the first step with M(x_k) <= 0.01, MFPT = dT^2 sum_{k <= k*} k J_k, and
    t_stop = (k* + 1) dT (its sim_time), by the power form, and the flux closure
    1 - M(k*) - dT sum_{k <= k*} J_k (mass neither left nor carried out by J);
  * the same by the eigen form (modal expansion of J), with cond(V), for the
    record: at v = 1000 its amplitudes carry round-off of order eps cond(V);
  * MFPT until T = 4 (the 11-12 horizon) with the conventions of
    comp_mfpt_by_time (k < floor(T / dT)), by the power form.

WORKERS (default 1) is the number of worker processes. With 1 the pairs run one
after another in this process, so each pair's wall times are its own uncontended
cost. Writes ../mfpt_96x96_v1000_N16.csv, with wall times per pair:
wall_build_s (the operator), wall_mass_s and wall_time_s (the two bases by the power
form), wall_power_s (their sum) and wall_eigen_s (eigendecomposition and the
eigen-form mass basis).
"""
import os, sys
# one BLAS thread per worker
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(R, "src", "intracellular_transport"), os.path.join(R, "src")]

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

AB = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
N = 16                  # tubes, evenly spaced
G, V = 96, 1000.0
THRESHOLD = 0.01        # mass retained at which the MFPT sum stops
T_HORIZON = 4.0         # the 11-12 horizon, for the time-basis MFPT
TAG = f"v{V:g}_N{N}"


def n_list(g):
    return np.arange(0, g, g // N, dtype=np.int64)


def warm_up():
    """Compile the solver's numba kernels in each worker, so wall_power_s is the engine's own cost."""
    warnings.filterwarnings("ignore")
    from computational_tools import mfpt_spectral as ms
    ms.MFPTEngine(16, 16, 1.0, 1.0, V, np.arange(0, 16, 2)).mfpt_by_mass(THRESHOLD)


def pair(args):
    a, b = args
    warnings.filterwarnings("ignore")        # spurious Accelerate matmul warnings on macOS
    from computational_tools import mfpt_spectral as ms
    t0 = time.perf_counter()
    e = ms.MFPTEngine(G, G, a, b, V, n_list(G))
    t1 = time.perf_counter()
    m = e.mfpt_by_mass(THRESHOLD)
    t2 = time.perf_counter()
    t = e.mfpt_by_time(T_HORIZON)
    t3 = time.perf_counter()
    try:
        me = e.modal_mfpt_by_mass(THRESHOLD)
        eig = dict(mfpt_eigen=me["mfpt"], t_stop_eigen=me["sim_time"], k_star_eigen=me["k_star"])
    except Exception as exc:                 # the eigen form may not survive cond(V) ~ 1e24
        print(f"({a:g}, {b:g}) eigen form failed: {exc}")
        eig = dict(mfpt_eigen=np.nan, t_stop_eigen=np.nan, k_star_eigen=-1)
    md = e.modal()
    t4 = time.perf_counter()
    return dict(a=a, b=b, mfpt=m["mfpt"], t_stop=m["sim_time"], k_star=m["k_star"],
                mass_at_k_star=m["mass_at_k_star"],
                mass_at_k_star_minus_1=m["mass_at_k_star_minus_1"],
                mass_out_by_flux=m["mass_out_by_flux"],
                flux_closure=1.0 - m["mass_at_k_star"] - m["mass_out_by_flux"],
                **eig, rel_diff_eigen_vs_power=abs(eig["mfpt_eigen"] / m["mfpt"] - 1),
                cond_V=md["cond_V"],
                mfpt_by_time_T4=t["mfpt"], K_T4=t["K"], mass_at_T4=t["mass_at_K"],
                mass_out_by_flux_T4=t["mass_out_by_flux"],
                dT=e.dT, n_state=e.n_state, n_reduced=e.n_reduced,
                invariance_residual=e.invariance_residual, mass_growth=e.mass_growth,
                wall_build_s=t1 - t0, wall_mass_s=t2 - t1, wall_time_s=t3 - t2,
                wall_power_s=t3 - t0, wall_eigen_s=t4 - t3)


def run(workers=1):
    pairs = [(a, b) for a in AB for b in AB]
    t0 = time.perf_counter()
    if workers == 1:
        warm_up()
        tw = time.perf_counter()
        d = pd.DataFrame([pair(p) for p in pairs])
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=warm_up) as ex:
            tw = time.perf_counter()
            d = pd.DataFrame(list(ex.map(pair, pairs)))
    path = os.path.join(OUT, f"mfpt_96x96_{TAG}.csv")
    d.to_csv(path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(d[["a", "b", "mfpt", "t_stop", "k_star", "flux_closure", "mfpt_eigen",
                 "rel_diff_eigen_vs_power", "cond_V", "mfpt_by_time_T4", "wall_build_s",
                 "wall_mass_s", "wall_time_s", "wall_eigen_s"]]
              .to_string(index=False))
    t_end = time.perf_counter()
    warm = f" ({tw - t0:.1f} s numba warm-up, {t_end - tw:.1f} s for the pairs)" if workers == 1 else ""
    print(f"\n{len(d)} pairs in {t_end - t0:.1f} s on {workers} worker(s){warm} -> {path}")
    return d


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
