"""The MFPT heat plot: MFPT until M = 0.01 over the 96x96, v = 1000, N = 16 (a, b) grid.

    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/heatmap_mfpt.py

Reads ../mfpt_96x96_v1000_N16.csv (run_mfpt_96.py). Layout as the 11-12 heatmaps
(2026-11-12_ab-grid-96x96_v1000_N16_tau0.01/scripts/heatmaps_96_power.py): rows a,
columns b, one sequential blue ramp. The MFPT spans almost five decades over
(a, b) in {0.1, .., 10^4}^2, so the colour is on a log scale, on limits rounded out
to 1, 2 or 5 times a power of ten. Each cell shows the MFPT (6 significant digits)
and, under it, t_stop: the time at which M first falls to 0.01, where the MFPT sum
stops.

Writes ../heatmap_mfpt_m0.01_96x96_v1000_N16.png and .pdf.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_mfpt_96 as rm

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

OUT = rm.OUT
AB = rm.AB
NAB = len(AB)
CMAP = LinearSegmentedColormap.from_list(
    "blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
HEAD = rf"96x96, v = 1000, N = {rm.N} evenly spaced, centred initial condition"
SRC = "MFPT by exact powers of the one-step operator (mfpt_spectral.MFPTEngine)"
DIGITS_SHOWN = 6


def sig(x, n):
    """x to n significant digits, trailing zeros kept, no trailing point."""
    return f"{x:#.{n}g}".rstrip(".")


def log_limits(z):
    """Limits rounded out to 1, 2 or 5 times a power of ten."""
    def snap(x, up):
        e = np.floor(np.log10(x))
        steps = np.array([1, 2, 5, 10]) * 10.0 ** e
        return steps[steps >= x][0] if up else steps[steps <= x][-1]
    return snap(z.min(), False), snap(z.max(), True)


def arr(d, col):
    d = d.set_index(["a", "b"])
    return np.array([[d.loc[(a, b), col] for b in AB] for a in AB])


def panel(ax, z, t, norm, title):
    """One (a, b) map: colour z on the log norm, z in bold and t_stop under it."""
    im = ax.imshow(z, cmap=CMAP, norm=norm, aspect="equal")
    for i in range(NAB):
        for j in range(NAB):
            ink = "white" if norm(z[i, j]) > 0.5 else "#1a1a1a"
            ax.text(j, i - 0.14, sig(z[i, j], DIGITS_SHOWN), ha="center", va="center",
                    color=ink, fontsize=10, fontweight="bold")
            ax.text(j, i + 0.2, rf"$t_{{stop}}$ {sig(t[i, j], 5)}", ha="center", va="center",
                    color=ink, fontsize=7.5)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, NAB, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, NAB, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(NAB), [f"{b:g}" for b in AB])
    ax.set_yticks(range(NAB), [f"{a:g}" for a in AB])
    ax.set_xlabel("b")
    ax.set_ylabel("a")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=11)
    return im


def main():
    d = pd.read_csv(os.path.join(OUT, f"mfpt_96x96_{rm.TAG}.csv"))
    z, t = arr(d, "mfpt"), arr(d, "t_stop")
    norm = LogNorm(*log_limits(z))
    fig, ax = plt.subplots(figsize=(11, 9.4))
    im = panel(ax, z, t, norm,
               r"MFPT until $M = 0.01$ per $(a, b)$, with $t_{stop}$ (first step with "
               r"$M \leq 0.01$) in each cell" + "\n" + HEAD + "\n" + SRC)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"MFPT ($M = 0.01$), log scale")
    cb.outline.set_visible(False)
    fig.tight_layout()
    stem = f"heatmap_mfpt_m0.01_96x96_{rm.TAG}"
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), dpi=150)
    plt.close(fig)
    print("written", os.path.join(OUT, stem + ".png"))


if __name__ == "__main__":
    main()
