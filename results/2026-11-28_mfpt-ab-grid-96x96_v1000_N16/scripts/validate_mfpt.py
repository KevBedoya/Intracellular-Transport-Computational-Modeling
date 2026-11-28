"""The spectral MFPT against the time-stepper, at N = 16, written to ../validation/.

    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py v1000 [WORKERS]
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py v1 [WORKERS]
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py 96 [WORKERS]

v1000 -- every (a, b) pair at v = 1000 on the 32x32, 48x48 and 64x64 grids (N = 16
         evenly spaced on each: N_LIST = 0, G/16, ..), against the time-stepper's own
         MFPT drivers, called directly so that a != b is allowed:
           mass basis: mfpt_comp_functions.comp_mfpt_by_mass_loss, threshold 0.01
                       (MFPT and sim_time);
           time basis: mfpt_comp_functions.comp_mfpt_by_time, T = 0.5.
         Each is compared with the power form (MFPTEngine.mfpt_by_mass /
         mfpt_by_time) and the eigen form (modal_mfpt_by_mass / modal_mfpt_by_time).
         -> validation/mfpt_spectral_vs_time_stepper_v1000_32_48_64.csv
v1    -- the same at v = 1 on 32x32, where the eigenvectors are far better
         conditioned (cond(V) ~ 1e3 - 1e5): it tells the eigen form's closed form
         apart from its round-off.
         -> validation/mfpt_spectral_vs_time_stepper_v1_32.csv
96    -- the time basis on the production grid, 96x96 at v = 1000, over T = 0.05
         (2.15 million steps, the window of the 11-12 time-stepper check) for
         (0.1, 100), (100, 0.1) and (10, 10).
         -> validation/mfpt_spectral_vs_time_stepper_v1000_96_T0.05.csv
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_mfpt_96 as rm                # sets the src path

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(HERE), "validation")
T_CHECK = 0.5
T_CHECK_96 = 0.05
PAIRS_96 = ((0.1, 100.0), (100.0, 0.1), (10.0, 10.0))


def stepper(args):
    """One time-stepper MFPT run: basis 'mass' (to M <= 0.01) or 'time' (to T)."""
    G, a, b, v, basis, T = args
    warnings.filterwarnings("ignore")
    from computational_tools import mfpt_comp_functions as mc, supplements as sup
    D_LAYER, A_LAYER = sup.initialize_layers(G, G)
    NL = rm.n_list(G)
    t0 = time.perf_counter()
    if basis == "mass":
        mfpt, sim_time = mc.comp_mfpt_by_mass_loss(G, G, a, b, v, NL, D_LAYER, A_LAYER,
                                                   10 ** 15, 1.0, 1.0, rm.THRESHOLD)
    else:
        mfpt = mc.comp_mfpt_by_time(G, G, a, b, v, NL, D_LAYER, A_LAYER, T, 10 ** 15)
        sim_time = np.nan
    return dict(G=G, a=a, b=b, basis=basis, mfpt_stepper=float(mfpt),
                sim_time_stepper=float(sim_time), wall_stepper_s=time.perf_counter() - t0)


def spectral(G, a, b, v, T, mass=True):
    """The power and eigen forms at one (G, a, b, v): both bases, and their wall times."""
    warnings.filterwarnings("ignore")
    from computational_tools import mfpt_spectral as ms
    t0 = time.perf_counter()
    e = ms.MFPTEngine(G, G, a, b, v, rm.n_list(G))
    t1 = time.perf_counter()
    pm = e.mfpt_by_mass(rm.THRESHOLD) if mass else None
    t2 = time.perf_counter()
    pt = e.mfpt_by_time(T)
    t3 = time.perf_counter()
    md = e.modal()
    em = None
    if mass:
        try:
            em = e.modal_mfpt_by_mass(rm.THRESHOLD)
        except Exception:
            em = dict(mfpt=np.nan, sim_time=np.nan, k_star=-1)
    et = e.modal_mfpt_by_time(T)
    t4 = time.perf_counter()
    return dict(dT=e.dT, n_reduced=e.n_reduced, cond_V=md["cond_V"], mass_growth=e.mass_growth,
                mass_power=pm, time_power=pt, mass_eigen=em, time_eigen=et,
                wall_build_s=t1 - t0, wall_power_mass_s=t2 - t1, wall_power_time_s=t3 - t2,
                wall_eigen_s=t4 - t3)


def rel(x, y):
    return np.abs(np.asarray(x, float) / np.asarray(y, float) - 1)


def digits(r):
    """Agreeing significant digits: -log10 of the relative difference, 0 at or above 1, 17 if identical."""
    r = np.asarray(r, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r > 0, np.clip(-np.log10(r), 0.0, None), np.where(r == 0, 17.0, np.nan))


def run_jobs(jobs, workers, cache):
    """The time-stepper runs, kept in ``cache`` (validation/time_stepper_*.csv) and reused from it."""
    if os.path.exists(cache):
        print(f"time-stepper runs from {cache}")
        return pd.read_csv(cache)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(stepper, j) for j in jobs]
        out = []
        for f in futs:
            r = f.result()
            print(f"  G={r['G']} ({r['a']:g}, {r['b']:g}) {r['basis']}: MFPT {r['mfpt_stepper']:.15g}"
                  f"  [{r['wall_stepper_s']:.0f} s]", flush=True)
            out.append(r)
    print(f"time-stepper pool: {time.perf_counter() - t0:.0f} s elapsed, {len(jobs)} jobs on "
          f"{workers} workers", flush=True)
    d = pd.DataFrame(out)
    d.to_csv(cache, index=False)
    return d


def check_lowres(v, grids, workers=5):
    # longest first: steps ~ G^4 (dT ~ G^-4), each step ~ G^2; a = 100 decays slowest
    jobs = [(G, a, b, v, basis, T_CHECK) for G in grids for a in rm.AB for b in rm.AB
            for basis in ("mass", "time")]
    jobs.sort(key=lambda j: -(j[0] ** 6) * (2.0 if j[4] == "mass" else 0.5) * (1 + (j[1] >= 100)))
    t0 = time.perf_counter()
    stem = f"v{v:g}_{'_'.join(map(str, grids))}"
    st = run_jobs(jobs, workers, os.path.join(OUT, f"time_stepper_mfpt_{stem}.csv"))
    st = st.set_index(["G", "a", "b", "basis"])
    rows = []
    for G in grids:
        for a in rm.AB:
            for b in rm.AB:
                s = spectral(G, a, b, v, T_CHECK)
                ms_, ts_ = st.loc[(G, a, b, "mass")], st.loc[(G, a, b, "time")]
                pm, em, pt, et = s["mass_power"], s["mass_eigen"], s["time_power"], s["time_eigen"]
                rows.append(dict(
                    G=G, N=rm.N, v=v, a=a, b=b, n_reduced=s["n_reduced"], cond_V=s["cond_V"],
                    mass_growth=s["mass_growth"],
                    # mass basis, M <= 0.01
                    mfpt_mass_stepper=ms_.mfpt_stepper, mfpt_mass_power=pm["mfpt"],
                    mfpt_mass_eigen=em["mfpt"],
                    rel_diff_mass_power=rel(pm["mfpt"], ms_.mfpt_stepper),
                    rel_diff_mass_eigen=rel(em["mfpt"], ms_.mfpt_stepper),
                    sim_time_stepper=ms_.sim_time_stepper, sim_time_power=pm["sim_time"],
                    sim_time_eigen=em["sim_time"],
                    k_star_stepper=int(round(ms_.sim_time_stepper / s["dT"])) - 1,
                    k_star_power=pm["k_star"], k_star_eigen=em["k_star"],
                    mass_at_k_star_power=pm["mass_at_k_star"],
                    # time basis, T = T_CHECK
                    T=T_CHECK, K=pt["K"],
                    mfpt_time_stepper=ts_.mfpt_stepper, mfpt_time_power=pt["mfpt"],
                    mfpt_time_eigen=et["mfpt"],
                    rel_diff_time_power=rel(pt["mfpt"], ts_.mfpt_stepper),
                    rel_diff_time_eigen=rel(et["mfpt"], ts_.mfpt_stepper),
                    # cost
                    wall_stepper_mass_s=ms_.wall_stepper_s, wall_stepper_time_s=ts_.wall_stepper_s,
                    wall_power_build_s=s["wall_build_s"], wall_power_mass_s=s["wall_power_mass_s"],
                    wall_power_time_s=s["wall_power_time_s"], wall_eigen_s=s["wall_eigen_s"]))
    d = pd.DataFrame(rows)
    for basis in ("mass", "time"):
        for form in ("power", "eigen"):
            d[f"digits_{basis}_{form}"] = digits(d[f"rel_diff_{basis}_{form}"])
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"mfpt_spectral_vs_time_stepper_{stem}.csv")
    d.to_csv(path, index=False)
    cols = ["G", "a", "b", "mfpt_mass_stepper", "digits_mass_power", "digits_mass_eigen",
            "k_star_stepper", "k_star_power", "k_star_eigen", "digits_time_power",
            "digits_time_eigen", "cond_V", "wall_stepper_mass_s"]
    with pd.option_context("display.width", 250):
        print(d[cols].to_string(index=False))
        print("\nminimum digits per grid:")
        print(d.groupby("G")[[c for c in d.columns if c.startswith("digits_")]].min().to_string())
    print(f"\n{time.perf_counter() - t0:.0f} s -> {path}")


def check_96(workers=3):
    jobs = [(rm.G, a, b, rm.V, "time", T_CHECK_96) for a, b in PAIRS_96]
    t0 = time.perf_counter()
    stem = f"v{rm.V:g}_{rm.G}_T{T_CHECK_96:g}"
    st = run_jobs(jobs, workers, os.path.join(OUT, f"time_stepper_mfpt_{stem}.csv"))
    rows = []
    for r in st.itertuples():
        s = spectral(rm.G, r.a, r.b, rm.V, T_CHECK_96, mass=False)
        pt, et = s["time_power"], s["time_eigen"]
        rows.append(dict(G=rm.G, N=rm.N, v=rm.V, a=r.a, b=r.b, T=T_CHECK_96, K=pt["K"],
                         n_reduced=s["n_reduced"], cond_V=s["cond_V"],
                         mfpt_time_stepper=r.mfpt_stepper, mfpt_time_power=pt["mfpt"],
                         mfpt_time_eigen=et["mfpt"],
                         rel_diff_time_power=rel(pt["mfpt"], r.mfpt_stepper),
                         rel_diff_time_eigen=rel(et["mfpt"], r.mfpt_stepper),
                         wall_stepper_time_s=r.wall_stepper_s,
                         wall_power_build_s=s["wall_build_s"],
                         wall_power_time_s=s["wall_power_time_s"]))
    d = pd.DataFrame(rows)
    for form in ("power", "eigen"):
        d[f"digits_time_{form}"] = digits(d[f"rel_diff_time_{form}"])
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"mfpt_spectral_vs_time_stepper_{stem}.csv")
    d.to_csv(path, index=False)
    with pd.option_context("display.width", 250):
        print(d.to_string(index=False))
    print(f"\n{time.perf_counter() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    w = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if sys.argv[1] == "v1000":
        check_lowres(1000.0, (32, 48, 64), w or 5)
    elif sys.argv[1] == "v1":
        check_lowres(1.0, (32,), w or 5)
    elif sys.argv[1] == "96":
        check_96(w or 3)
    else:
        raise SystemExit(__doc__)
