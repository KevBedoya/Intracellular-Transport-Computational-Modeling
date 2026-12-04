"""The spectral MFPT against the time-stepper, at N = 16, written to ../validation/.

    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py v1000 [WORKERS]
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py v1 [WORKERS]
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py 96 [WORKERS]
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py ext [WORKERS]
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py ulp [WORKERS]
    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/validate_mfpt.py grids [WORKERS]

v1000, v1 and 96 are the checks of the first run, over (a, b) in {0.1, 1, 10, 100}^2
(AB_VAL); ext, ulp and grids were added when the grid was extended to a, b = 10^4.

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
ext   -- the 20 pairs with a or b in {1000, 10000}, at v = 1000, against the
         time-stepper as in v1000:
           time basis, T = 0.5, on 32x32 and 48x48, every pair;
           mass basis on 32x32, where it takes at most MASS_STEP_CAP steps (the
             spectral k* + 1; the cap leaves out the slowest pairs, whose runs
             would take hours to weeks);
           time basis on 96x96 over T = 0.05 for PAIRS_96_EXT.
         Each 32x32 mass-basis row also has the power form's round-off estimate
         of ulp (ulp_spread_mass_power), to set beside its measured difference.
         -> validation/mfpt_spectral_vs_time_stepper_v1000_ext.csv
ulp   -- the power form's sensitivity to round-off in P_s on the production grid,
         every pair: the MFPT until M = 0.01 recomputed with each entry of P_s
         multiplied by (1 + eps u), u uniform on [-1, 1], eps = 2.2e-16 (one
         ulp), in N_ULP draws. The largest relative change is ulp_spread.
         -> validation/mfpt_power_ulp_perturbation_96.csv
grids -- the power form's MFPT until M = 0.01 at G = 32, 48, 64 and 96 for every
         pair (N_LIST = 0, G/16, ..): how far each value is from grid convergence.
         -> validation/mfpt_power_grid_dependence.csv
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
AB_VAL = [0.1, 1.0, 10.0, 100.0]        # the (a, b) values of v1000, v1 and 96
PAIRS_EXT = [(a, b) for a in rm.AB for b in rm.AB if max(a, b) >= 1000]
GRIDS_EXT_TIME = (32, 48)
G_EXT_MASS = 32
MASS_STEP_CAP = 2 * 10 ** 8             # time-stepper steps allowed for an ext mass-basis run
PAIRS_96_EXT = ((10000.0, 0.1), (0.1, 10000.0), (10000.0, 10000.0))
GRIDS_DEP = (32, 48, 64, 96)
N_ULP = 8
EPS = np.finfo(float).eps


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
    jobs = [(G, a, b, v, basis, T_CHECK) for G in grids for a in AB_VAL for b in AB_VAL
            for basis in ("mass", "time")]
    jobs.sort(key=lambda j: -(j[0] ** 6) * (2.0 if j[4] == "mass" else 0.5) * (1 + (j[1] >= 100)))
    t0 = time.perf_counter()
    stem = f"v{v:g}_{'_'.join(map(str, grids))}"
    st = run_jobs(jobs, workers, os.path.join(OUT, f"time_stepper_mfpt_{stem}.csv"))
    st = st.set_index(["G", "a", "b", "basis"])
    rows = []
    for G in grids:
        for a in AB_VAL:
            for b in AB_VAL:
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


def ulp_spread(e, nrep=N_ULP, seed=0):
    """The power form's MFPT until M = 0.01 with P_s as built and with each entry multiplied by
    (1 + eps u), u uniform on [-1, 1], in ``nrep`` draws: the largest relative change and the
    range of k* over the draws."""
    base = e.mfpt_by_mass(rm.THRESHOLD)
    P0, pow0 = e.P, e._pow
    rng = np.random.default_rng(seed)
    mf, ks = [], []
    try:
        for _ in range(nrep):
            e.P = P0 * (1.0 + EPS * rng.uniform(-1.0, 1.0, P0.shape))
            e._pow = [e.P]
            m = e.mfpt_by_mass(rm.THRESHOLD)
            mf.append(m["mfpt"])
            ks.append(m["k_star"])
    finally:
        e.P, e._pow = P0, pow0
    return dict(mfpt=base["mfpt"], t_stop=base["sim_time"], k_star=base["k_star"],
                flux_closure=1.0 - base["mass_at_k_star"] - base["mass_out_by_flux"],
                ulp_spread=float(np.max(rel(mf, base["mfpt"]))),
                k_star_ulp_min=min(ks), k_star_ulp_max=max(ks))


def check_ext(workers=4):
    """The pairs with a or b >= 1000 against the time-stepper (see the module docstring)."""
    warnings.filterwarnings("ignore")
    from computational_tools import mfpt_spectral as ms, numerical_tools as num
    t0 = time.perf_counter()
    # (job, steps); the mass basis runs only where the spectral k* + 1 is within the cap
    jobs, skipped = [], []
    for a, b in PAIRS_EXT:
        for G in GRIDS_EXT_TIME:
            jobs.append(((G, a, b, rm.V, "time", T_CHECK), num.compute_K(G, G, T_CHECK, 1.0, 1.0)))
        e = ms.MFPTEngine(G_EXT_MASS, G_EXT_MASS, a, b, rm.V, rm.n_list(G_EXT_MASS))
        steps = e.first_step_at_or_below(rm.THRESHOLD) + 1
        job = ((G_EXT_MASS, a, b, rm.V, "mass", T_CHECK), steps)
        (jobs if steps <= MASS_STEP_CAP else skipped).append(job)
    for a, b in PAIRS_96_EXT:
        jobs.append(((rm.G, a, b, rm.V, "time", T_CHECK_96),
                     num.compute_K(rm.G, rm.G, T_CHECK_96, 1.0, 1.0)))
    for (G, a, b, *_), steps in skipped:
        print(f"  G={G} ({a:g}, {b:g}) mass basis not run: {steps:,} steps > {MASS_STEP_CAP:,}")
    # longest first: the cost of a step grows as G^2
    jobs.sort(key=lambda j: -j[1] * j[0][0] ** 2)
    st = run_jobs([j for j, _ in jobs], workers, os.path.join(OUT, "time_stepper_mfpt_v1000_ext.csv"))
    st = st.set_index(["G", "a", "b", "basis"])
    rows = []
    for G in GRIDS_EXT_TIME + (rm.G,):
        T = T_CHECK_96 if G == rm.G else T_CHECK
        for a, b in (PAIRS_96_EXT if G == rm.G else PAIRS_EXT):
            mass_run = (G, a, b, "mass") in st.index
            s = spectral(G, a, b, rm.V, T, mass=(G == G_EXT_MASS))
            ts_ = st.loc[(G, a, b, "time")]
            pt, et = s["time_power"], s["time_eigen"]
            row = dict(G=G, N=rm.N, v=rm.V, a=a, b=b, n_reduced=s["n_reduced"], cond_V=s["cond_V"],
                       mass_growth=s["mass_growth"], mass_basis_run=mass_run)
            if G == G_EXT_MASS:
                pm, em = s["mass_power"], s["mass_eigen"]
                ms_ = st.loc[(G, a, b, "mass")] if mass_run else None
                u = ulp_spread(ms.MFPTEngine(G, G, a, b, rm.V, rm.n_list(G)))
                row.update(
                    mfpt_mass_stepper=ms_.mfpt_stepper if mass_run else np.nan,
                    mfpt_mass_power=pm["mfpt"], mfpt_mass_eigen=em["mfpt"],
                    rel_diff_mass_power=rel(pm["mfpt"], ms_.mfpt_stepper) if mass_run else np.nan,
                    rel_diff_mass_eigen=rel(em["mfpt"], ms_.mfpt_stepper) if mass_run else np.nan,
                    ulp_spread_mass_power=u["ulp_spread"],
                    sim_time_stepper=ms_.sim_time_stepper if mass_run else np.nan,
                    sim_time_power=pm["sim_time"], sim_time_eigen=em["sim_time"],
                    k_star_stepper=(int(round(ms_.sim_time_stepper / s["dT"])) - 1 if mass_run
                                    else np.nan),
                    k_star_power=pm["k_star"], k_star_eigen=em["k_star"],
                    mass_at_k_star_power=pm["mass_at_k_star"],
                    flux_closure_power=1.0 - pm["mass_at_k_star"] - pm["mass_out_by_flux"])
            row.update(
                T=T, K=pt["K"],
                mfpt_time_stepper=ts_.mfpt_stepper, mfpt_time_power=pt["mfpt"],
                mfpt_time_eigen=et["mfpt"],
                rel_diff_time_power=rel(pt["mfpt"], ts_.mfpt_stepper),
                rel_diff_time_eigen=rel(et["mfpt"], ts_.mfpt_stepper),
                wall_stepper_mass_s=(st.loc[(G, a, b, "mass")].wall_stepper_s if mass_run
                                     else np.nan),
                wall_stepper_time_s=ts_.wall_stepper_s,
                wall_power_build_s=s["wall_build_s"], wall_power_mass_s=s["wall_power_mass_s"],
                wall_power_time_s=s["wall_power_time_s"], wall_eigen_s=s["wall_eigen_s"])
            rows.append(row)
    d = pd.DataFrame(rows)
    d["k_star_stepper"] = d["k_star_stepper"].astype("Int64")
    for basis in ("mass", "time"):
        for form in ("power", "eigen"):
            d[f"digits_{basis}_{form}"] = digits(d[f"rel_diff_{basis}_{form}"])
    d["digits_ulp_mass_power"] = digits(d["ulp_spread_mass_power"])
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "mfpt_spectral_vs_time_stepper_v1000_ext.csv")
    d.to_csv(path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(d[["G", "a", "b", "mfpt_mass_stepper", "digits_mass_power", "digits_ulp_mass_power",
                 "k_star_stepper", "k_star_power", "digits_mass_eigen", "mfpt_time_stepper",
                 "digits_time_power", "digits_time_eigen", "cond_V"]].to_string(index=False))
        print("\nminimum digits per grid:")
        print(d.groupby("G")[[c for c in d.columns if c.startswith("digits_")]].min().to_string())
    print(f"\n{time.perf_counter() - t0:.0f} s -> {path}")


def ulp_pair(args):
    a, b = args
    warnings.filterwarnings("ignore")
    from computational_tools import mfpt_spectral as ms
    t0 = time.perf_counter()
    u = ulp_spread(ms.MFPTEngine(rm.G, rm.G, a, b, rm.V, rm.n_list(rm.G)))
    return dict(G=rm.G, N=rm.N, v=rm.V, a=a, b=b, **u, n_draws=N_ULP,
                wall_s=time.perf_counter() - t0)


def check_ulp(workers=4):
    t0 = time.perf_counter()
    pairs = [(a, b) for a in rm.AB for b in rm.AB]
    with ProcessPoolExecutor(max_workers=workers, initializer=rm.warm_up) as ex:
        d = pd.DataFrame(list(ex.map(ulp_pair, pairs)))
    d["digits_ulp"] = digits(d.ulp_spread)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "mfpt_power_ulp_perturbation_96.csv")
    d.to_csv(path, index=False)
    with pd.option_context("display.width", 250):
        print(d[["a", "b", "mfpt", "k_star", "flux_closure", "ulp_spread", "digits_ulp",
                 "k_star_ulp_min", "k_star_ulp_max", "wall_s"]].to_string(index=False))
    print(f"\n{time.perf_counter() - t0:.0f} s -> {path}")


def grid_pair(args):
    G, a, b = args
    warnings.filterwarnings("ignore")
    from computational_tools import mfpt_spectral as ms
    t0 = time.perf_counter()
    e = ms.MFPTEngine(G, G, a, b, rm.V, rm.n_list(G))
    m = e.mfpt_by_mass(rm.THRESHOLD)
    return dict(G=G, N=rm.N, v=rm.V, a=a, b=b, mfpt=m["mfpt"], t_stop=m["sim_time"],
                k_star=m["k_star"], flux_closure=1.0 - m["mass_at_k_star"] - m["mass_out_by_flux"],
                dT=e.dT, n_reduced=e.n_reduced, wall_s=time.perf_counter() - t0)


def check_grids(workers=4):
    t0 = time.perf_counter()
    jobs = [(G, a, b) for G in GRIDS_DEP for a in rm.AB for b in rm.AB]
    with ProcessPoolExecutor(max_workers=workers, initializer=rm.warm_up) as ex:
        d = pd.DataFrame(list(ex.map(grid_pair, jobs[::-1])))[::-1].reset_index(drop=True)
    ref = d[d.G == rm.G].set_index(["a", "b"]).mfpt
    d[f"mfpt_over_G{rm.G}"] = [r.mfpt / ref.loc[(r.a, r.b)] for r in d.itertuples()]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "mfpt_power_grid_dependence.csv")
    d.to_csv(path, index=False)
    with pd.option_context("display.width", 250):
        print(d.pivot_table(index=["a", "b"], columns="G", values="mfpt").to_string())
        print(f"\nMFPT over the G = {rm.G} value:")
        print(d.pivot_table(index=["a", "b"], columns="G", values=f"mfpt_over_G{rm.G}")
              .to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\n{time.perf_counter() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    w = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if sys.argv[1] == "v1000":
        check_lowres(1000.0, (32, 48, 64), w or 5)
    elif sys.argv[1] == "v1":
        check_lowres(1.0, (32,), w or 5)
    elif sys.argv[1] == "96":
        check_96(w or 3)
    elif sys.argv[1] == "ext":
        check_ext(w or 4)
    elif sys.argv[1] == "ulp":
        check_ulp(w or 4)
    elif sys.argv[1] == "grids":
        check_grids(w or 4)
    else:
        raise SystemExit(__doc__)
