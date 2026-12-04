"""The wall-time log of this directory: every timed run, per job and in total.

    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/log_walltimes.py

Collects the wall times (time.perf_counter around each call) that the run scripts
store per job, and the elapsed totals they print to logs/:

  ../mfpt_96x96_<TAG>.csv                                    run_mfpt_96.py (production)
  ../validation/mfpt_spectral_vs_time_stepper_v1000_32_48_64.csv   validate_mfpt.py v1000
  ../validation/mfpt_spectral_vs_time_stepper_v1000_96_T0.05.csv   validate_mfpt.py 96
  ../validation/mfpt_spectral_vs_time_stepper_v1_32.csv            validate_mfpt.py v1
  ../validation/mfpt_spectral_vs_time_stepper_v1000_ext.csv        validate_mfpt.py ext
  ../validation/mfpt_power_ulp_perturbation_96.csv                 validate_mfpt.py ulp
  ../validation/mfpt_power_grid_dependence.csv                     validate_mfpt.py grids
  ../logs/run_mfpt_96.log, ../logs/validate_mfpt.log,
  ../logs/validate_mfpt_ext.log                                    their printed output

and writes ../wall_times.csv (one row per timed call) and ../wall_times.md. The
time-stepper's rate is its steps per second: k* + 1 steps for the mass basis
(comp_mfpt_by_mass_loss steps once more after computing the flux at k*) and
K = floor(T / dT) for the time basis.
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_mfpt_96 as rm
from validate_mfpt import N_ULP

import numpy as np
import pandas as pd

OUT = rm.OUT
VAL = os.path.join(OUT, "validation")
LOGS = os.path.join(OUT, "logs")
MACHINE = ("Apple M5, 10 cores (4 performance, 6 efficiency), 32 GB; June-2026/.venv Python, "
           "one BLAS and numba thread per process")
LOWRES = "mfpt_spectral_vs_time_stepper_v1000_32_48_64.csv"
CHECK96 = "mfpt_spectral_vs_time_stepper_v1000_96_T0.05.csv"
V1 = "mfpt_spectral_vs_time_stepper_v1_32.csv"
EXT = "mfpt_spectral_vs_time_stepper_v1000_ext.csv"
ULP = "mfpt_power_ulp_perturbation_96.csv"
GRIDS = "mfpt_power_grid_dependence.csv"
# The runs of 2026-12-03, when (a, b) was extended to 10^4: production for N = 8 then
# N = 16, then ulp and grids for N = 8 then N = 16, then the two ext runs together.
PRODUCTION_1203 = ("`run_mfpt_96.py 1` (2026-12-03, 36 pairs; the 16 pairs of 11-28 were rerun with "
                   "it): one pair after another in one process, N = 8 then N = 16, before the "
                   "12-03 checks, with no other run of this study.")
ULP_GRIDS_1203 = ("`validate_mfpt.py ulp` and `grids` (2026-12-03): 4 workers each, one after "
                  "another, with no other run of this study.")
EXT_1203 = {
    8: "`validate_mfpt.py ext` (2026-12-03): 4 workers, beside the N = 16 ext run's 4 for 2350 s "
       "of its 2964 s (8 processes on the 10 cores). Its spectral part ran in the parent after "
       "the pool, after the N = 16 run had ended.",
    16: "`validate_mfpt.py ext` (2026-12-03): 4 workers, beside the N = 8 ext run's 4 throughout "
        "(8 processes on the 10 cores). Its spectral part ran in the parent after the pool, "
        "beside the N = 8 pool.",
}
# What else ran beside each timed run (2026-11-28). The two validate_mfpt.py chains, N = 8
# (v1000 on 5 workers, then 96 on 3) and N = 16 (v1000 on 5, 96 on 3, v1 on 5), were
# started together at 11:24; production was rerun on 1 worker after both had ended.
CONDITIONS = {
    8: ["`validate_mfpt.py v1000`: 5 workers, beside the N = 16 chain's 5 (10 processes on the "
        "10 cores), so a job's rate depends on whether it got a performance or an efficiency core. "
        "Its spectral part ran in the parent after the pool, beside the N = 16 pool.",
        "`validate_mfpt.py 96`: 3 workers, beside the N = 16 chain's 5.",
        "`validate_mfpt.py v1`: the first run of the script, before the two chains were started; "
        "its printed output was not kept.",
        PRODUCTION_1203, ULP_GRIDS_1203, EXT_1203[8]],
    16: ["`validate_mfpt.py v1000`: 5 workers, beside the N = 8 chain (5 workers, then 3) for "
         "6800 s of its 7067 s, so a job's rate depends on whether it got a performance or an "
         "efficiency core.",
         "`validate_mfpt.py 96`: 3 workers, with nothing else running.",
         "`validate_mfpt.py v1`: 5 workers, with nothing else running.",
         PRODUCTION_1203, ULP_GRIDS_1203, EXT_1203[16]],
}


def s_(x):
    """Seconds to 3 significant digits, whole seconds from 100 s."""
    if not np.isfinite(x):
        return "-"
    return f"{x:.0f}" if x >= 100 else f"{x:.3g}"


def hms(x):
    h, r = divmod(int(round(x)), 3600)
    m, s = divmod(r, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


def table(rows, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def read(name):
    p = os.path.join(VAL, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def log_lines(name):
    p = os.path.join(LOGS, name)
    return open(p).read().splitlines() if os.path.exists(p) else []


def long_rows():
    """Every timed call as (stage, G, v, a, b, method, basis, part, steps, wall_s)."""
    rows = []
    prod = pd.read_csv(os.path.join(OUT, f"mfpt_96x96_{rm.TAG}.csv"))
    for r in prod.itertuples():
        base = dict(stage="production", G=rm.G, v=rm.V, a=r.a, b=r.b)
        rows += [dict(base, method="power", basis="-", part="build", wall_s=r.wall_build_s),
                 dict(base, method="power", basis="mass", part="sum", steps=r.k_star + 1,
                      wall_s=r.wall_mass_s),
                 dict(base, method="power", basis="time", part="sum", steps=r.K_T4,
                      wall_s=r.wall_time_s),
                 dict(base, method="eigen", basis="mass", part="decomposition and sum",
                      wall_s=r.wall_eigen_s)]
    for name, stage in ((LOWRES, "validation v1000"), (V1, "validation v1")):
        d = read(name)
        if d is None:
            continue
        for r in d.itertuples():
            base = dict(stage=stage, G=r.G, v=r.v, a=r.a, b=r.b)
            rows += [dict(base, method="time-stepper", basis="mass", part="run",
                          steps=r.k_star_stepper + 1, wall_s=r.wall_stepper_mass_s),
                     dict(base, method="time-stepper", basis="time", part="run", steps=r.K,
                          wall_s=r.wall_stepper_time_s),
                     dict(base, method="power", basis="-", part="build", wall_s=r.wall_power_build_s),
                     dict(base, method="power", basis="mass", part="sum", wall_s=r.wall_power_mass_s),
                     dict(base, method="power", basis="time", part="sum", wall_s=r.wall_power_time_s),
                     dict(base, method="eigen", basis="both", part="decomposition and sums",
                          wall_s=r.wall_eigen_s)]
    d = read(CHECK96)
    if d is not None:
        for r in d.itertuples():
            base = dict(stage="validation 96", G=r.G, v=r.v, a=r.a, b=r.b)
            rows += [dict(base, method="time-stepper", basis="time", part="run", steps=r.K,
                          wall_s=r.wall_stepper_time_s),
                     dict(base, method="power", basis="-", part="build", wall_s=r.wall_power_build_s),
                     dict(base, method="power", basis="time", part="sum", wall_s=r.wall_power_time_s)]
    d = read(EXT)
    if d is not None:
        for r in d.itertuples():
            base = dict(stage="validation ext", G=r.G, v=r.v, a=r.a, b=r.b)
            if r.mass_basis_run:
                rows.append(dict(base, method="time-stepper", basis="mass", part="run",
                                 steps=int(r.k_star_stepper) + 1, wall_s=r.wall_stepper_mass_s))
            rows += [dict(base, method="time-stepper", basis="time", part="run", steps=r.K,
                          wall_s=r.wall_stepper_time_s),
                     dict(base, method="power", basis="-", part="build", wall_s=r.wall_power_build_s)]
            if r.G == 32:
                rows.append(dict(base, method="power", basis="mass", part="sum",
                                 wall_s=r.wall_power_mass_s))
            rows += [dict(base, method="power", basis="time", part="sum", wall_s=r.wall_power_time_s),
                     dict(base, method="eigen", basis="both" if r.G == 32 else "time",
                          part="decomposition and sums", wall_s=r.wall_eigen_s)]
    for name, stage, part in ((ULP, "ulp check", f"build + 1 + {N_ULP} perturbed mass-basis sums"),
                              (GRIDS, "grid dependence", "build + mass-basis sum")):
        d = read(name)
        if d is not None:
            rows += [dict(stage=stage, G=r.G, v=r.v, a=r.a, b=r.b, method="power", basis="mass",
                          part=part, wall_s=r.wall_s) for r in d.itertuples()]
    d = pd.DataFrame(rows)
    d.insert(0, "N", rm.N)
    d["steps"] = d["steps"].astype("Int64")
    d["steps_per_s"] = d["steps"] / d["wall_s"]
    d.loc[d.method != "time-stepper", "steps_per_s"] = np.nan
    return d


def elapsed_section():
    """The elapsed totals the scripts printed, as written in logs/."""
    pat = re.compile(r"(\d+ pairs in .* s on .*|time-stepper pool: .*|^\d+ s -> .*)$")
    out = []
    for name in ("validate_mfpt.log", "validate_mfpt_ext.log", "run_mfpt_96.log"):
        hits = [m.group(1).replace(OUT + os.sep, "") for m in map(pat.search, log_lines(name)) if m]
        out += [f"- `logs/{name}`: {h}" for h in hits]
    return "\n".join(out) if out else "(no logs yet)"


def md(d):
    prod = pd.read_csv(os.path.join(OUT, f"mfpt_96x96_{rm.TAG}.csv"))
    lo, c96, v1, ext = read(LOWRES), read(CHECK96), read(V1), read(EXT)
    ulp, grids = read(ULP), read(GRIDS)
    L = [f"# Wall times: MFPT over the (a, b) grid, 96x96, v = 1000, N = {rm.N}", "",
         f"Measured on {MACHINE}. Every wall time is `time.perf_counter()` around one call. "
         "`wall_times.csv` has one row per timed call (written by `scripts/log_walltimes.py` "
         "from the CSVs and logs below), and the run logs are in `logs/`.", "",
         "What else was running:", ""] + [f"- {c}" for c in CONDITIONS[rm.N]] + [""]

    # summary
    L += ["## Summary", ""]
    rows = []
    pw = prod.wall_power_s
    rows.append(["production 96x96, M <= 0.01 and T = 4", "power form (build + both bases)",
                 len(prod), s_(pw.sum()), f"{s_(pw.min())} – {s_(pw.max())}"])
    rows.append(["", "eigen form", len(prod), s_(prod.wall_eigen_s.sum()),
                 f"{s_(prod.wall_eigen_s.min())} – {s_(prod.wall_eigen_s.max())}"])
    for name, lab, x in ((LOWRES, "validation 32/48/64, v = 1000", lo), (V1, "validation 32, v = 1", v1)):
        if x is None:
            continue
        st = pd.concat([x.wall_stepper_mass_s, x.wall_stepper_time_s])
        sp = x.wall_power_build_s + x.wall_power_mass_s + x.wall_power_time_s
        rows.append([lab + ", both bases", "time-stepper", len(st), f"{s_(st.sum())} ({hms(st.sum())})",
                     f"{s_(st.min())} – {s_(st.max())}"])
        rows.append(["", "power form (build + both bases)", len(sp), s_(sp.sum()),
                     f"{s_(sp.min())} – {s_(sp.max())}"])
        rows.append(["", "eigen form", len(x), s_(x.wall_eigen_s.sum()),
                     f"{s_(x.wall_eigen_s.min())} – {s_(x.wall_eigen_s.max())}"])
    if c96 is not None:
        sp = c96.wall_power_build_s + c96.wall_power_time_s
        rows.append(["validation 96x96, T = 0.05", "time-stepper", len(c96),
                     f"{s_(c96.wall_stepper_time_s.sum())}",
                     f"{s_(c96.wall_stepper_time_s.min())} – {s_(c96.wall_stepper_time_s.max())}"])
        rows.append(["", "power form (build + time basis)", len(c96), s_(sp.sum()),
                     f"{s_(sp.min())} – {s_(sp.max())}"])
    if ext is not None:
        st = pd.concat([ext.wall_stepper_mass_s.dropna(), ext.wall_stepper_time_s])
        sp = ext.wall_power_build_s + ext.wall_power_mass_s + ext.wall_power_time_s
        rows.append(["validation ext (a or b >= 1000): 32x32 both bases, 48x48 and 96x96 time basis",
                     "time-stepper", len(st), f"{s_(st.sum())} ({hms(st.sum())})",
                     f"{s_(st.min())} – {s_(st.max())}"])
        rows.append(["", "power form (build + bases run)", len(sp), s_(sp.sum()),
                     f"{s_(sp.min())} – {s_(sp.max())}"])
    for x, lab in ((ulp, f"ulp check, 96x96 ({N_ULP} perturbed copies of P_s per pair)"),
                   (grids, "grid dependence, G = 32, 48, 64, 96")):
        if x is not None:
            rows.append([lab, "power form", len(x), s_(x.wall_s.sum()),
                         f"{s_(x.wall_s.min())} – {s_(x.wall_s.max())}"])
    L += [table(rows, ["run", "method", "calls", "sum of wall times (s)", "per call (s)"]), ""]
    L += ["Elapsed, as printed by the scripts:", "", elapsed_section(), ""]

    # production
    L += ["## Production, 96x96 (`run_mfpt_96.py`)", "",
          "Per pair: the operator build, the mass basis (M <= 0.01) and the time basis (T = 4) by "
          "the power form, and the eigen form (eigendecomposition and its mass basis).", ""]
    rows = [[f"{r.a:g}", f"{r.b:g}", f"{r.k_star:,}", s_(r.wall_build_s), s_(r.wall_mass_s),
             s_(r.wall_time_s), s_(r.wall_power_s), s_(r.wall_eigen_s)] for r in prod.itertuples()]
    L += [table(rows, ["a", "b", "k*", "build (s)", "mass basis (s)", "time basis (s)",
                       "power total (s)", "eigen (s)"]), ""]

    # the time-stepper at 96, estimated
    if c96 is not None:
        rate = (c96.K / c96.wall_stepper_time_s).median()
        est = (prod.k_star + 1) / rate
        L += ["### The time-stepper on the production grid (estimate; not run)", "",
              f"At the median rate of the 96x96 check, {rate:,.0f} steps/s, the time-stepper would "
              f"need {hms(est.min())} to {hms(est.max())} per pair for the mass basis "
              f"(k* + 1 = {prod.k_star.min() + 1:,} to {prod.k_star.max() + 1:,} steps), "
              f"{est.sum() / 3600:,.0f} h for the {len(prod)} pairs on one core"
              + (f" ({est.sum() / 3600 / 24 / 365.25:,.1f} years). " if est.sum() > 3.16e7 else ". ") +
              f"The power form took {s_(prod.wall_power_s.sum())} s for all {len(prod)}, both bases.",
              ""]

    # low-resolution validation
    for x, title in ((lo, "v = 1000 on 32x32, 48x48 and 64x64"), (v1, "v = 1 on 32x32")):
        if x is None:
            continue
        L += [f"## Validation, {title} (`validate_mfpt.py`)", ""]
        rows = []
        for G, g in x.groupby("G"):
            sm, stt = g.wall_stepper_mass_s, g.wall_stepper_time_s
            rm_ = ((g.k_star_stepper + 1) / sm).median()
            pw = g.wall_power_build_s + g.wall_power_mass_s + g.wall_power_time_s
            ratio = ((sm + stt) / pw).median()
            rows.append([G, f"{s_(sm.median())} ({s_(sm.min())} – {s_(sm.max())})",
                         f"{s_(stt.median())} ({s_(stt.min())} – {s_(stt.max())})",
                         f"{rm_:,.0f}", s_(g.wall_power_build_s.median()),
                         s_(g.wall_power_mass_s.median()), s_(g.wall_power_time_s.median()),
                         s_(g.wall_eigen_s.median()), f"{ratio:,.0f}"])
        L += [table(rows, ["G", "time-stepper, mass (s): median (range)",
                           "time-stepper, time (s): median (range)", "time-stepper steps/s (mass)",
                           "power build (s)", "power mass (s)", "power time (s)", "eigen (s)",
                           "time-stepper / power, median per pair"]), "",
              "Both bases are summed per pair for the ratio. The first spectral call of the run "
              "includes the numba compilation of the solver's kernels (about 1.4 s, in its build "
              "time).", "", "Per pair:", ""]
        rows = [[r.G, f"{r.a:g}", f"{r.b:g}", f"{r.k_star_stepper + 1:,}", s_(r.wall_stepper_mass_s),
                 f"{r.K:,}", s_(r.wall_stepper_time_s), s_(r.wall_power_build_s),
                 s_(r.wall_power_mass_s), s_(r.wall_power_time_s), s_(r.wall_eigen_s)]
                for r in x.itertuples()]
        L += [table(rows, ["G", "a", "b", "steps (mass)", "time-stepper mass (s)", "steps (time)",
                           "time-stepper time (s)", "power build (s)", "power mass (s)",
                           "power time (s)", "eigen (s)"]), ""]

    if c96 is not None:
        L += ["## Validation, 96x96 over T = 0.05 (`validate_mfpt.py 96`)", ""]
        rows = [[f"{r.a:g}", f"{r.b:g}", f"{r.K:,}", s_(r.wall_stepper_time_s),
                 f"{r.K / r.wall_stepper_time_s:,.0f}", s_(r.wall_power_build_s),
                 s_(r.wall_power_time_s)] for r in c96.itertuples()]
        L += [table(rows, ["a", "b", "steps", "time-stepper (s)", "steps/s", "power build (s)",
                           "power time basis (s)"]), ""]
    if ext is not None:
        L += ["## Validation, pairs with a or b >= 1000 (`validate_mfpt.py ext`)", "",
              "Time basis over T = 0.5 on 32x32 and 48x48 and over T = 0.05 on 96x96; mass basis "
              "on 32x32 where the run takes at most 2e8 steps (`-` where it was not run).", ""]
        rows = [[r.G, f"{r.a:g}", f"{r.b:g}",
                 f"{int(r.k_star_stepper) + 1:,}" if r.mass_basis_run else "-",
                 s_(r.wall_stepper_mass_s),
                 f"{(r.k_star_stepper + 1) / r.wall_stepper_mass_s:,.0f}" if r.mass_basis_run else "-",
                 f"{r.K:,}", s_(r.wall_stepper_time_s), f"{r.K / r.wall_stepper_time_s:,.0f}",
                 s_(r.wall_power_build_s + r.wall_power_mass_s + r.wall_power_time_s)]
                for r in ext.itertuples()]
        L += [table(rows, ["G", "a", "b", "steps (mass)", "time-stepper mass (s)", "steps/s (mass)",
                           "steps (time)", "time-stepper time (s)", "steps/s (time)",
                           "power, build + bases (s)"]), ""]
    return "\n".join(L)


def main():
    d = long_rows()
    d.to_csv(os.path.join(OUT, "wall_times.csv"), index=False)
    with open(os.path.join(OUT, "wall_times.md"), "w") as f:
        f.write(md(d))
    print("written", os.path.join(OUT, "wall_times.md"), "and wall_times.csv,", len(d), "rows")


if __name__ == "__main__":
    main()
