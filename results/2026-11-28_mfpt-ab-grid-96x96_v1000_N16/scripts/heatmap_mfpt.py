"""The MFPT heat plot: MFPT until M = 0.01 over the 96x96, v = 1000, N = 16 (a, b) grid.

    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/heatmap_mfpt.py

Reads ../mfpt_96x96_v1000_N16.csv (run_mfpt_96.py). Layout as the 11-12 heatmaps
(2026-11-12_ab-grid-96x96_v1000_N16_tau0.01/scripts/heatmaps_96_power.py): rows a,
columns b, one sequential blue ramp on limits rounded out to the leading digit of
the span. Each cell shows the MFPT and, under it, t_stop: the time at which M
first falls to 0.01, where the MFPT sum stops.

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
from matplotlib.colors import LinearSegmentedColormap

OUT = rm.OUT
AB = rm.AB
CMAP = LinearSegmentedColormap.from_list(
    "blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
HEAD = rf"96x96, v = 1000, N = {rm.N} evenly spaced, centred initial condition"
SRC = "MFPT by exact powers of the one-step operator (mfpt_spectral.MFPTEngine)"


def nice_limits(z):
    """Limits rounded out to the leading digit of the span."""
    span = z.max() - z.min()
    step = 10.0 ** np.floor(np.log10(span)) if span > 0 else 1.0
    return np.floor(z.min() / step) * step, np.ceil(z.max() / step) * step


def arr(d, col):
    d = d.set_index(["a", "b"])
    return np.array([[d.loc[(a, b), col] for b in AB] for a in AB])


def panel(ax, z, t, lo, hi, title):
    """One 4x4 (a, b) map: colour z on [lo, hi], z in bold and t_stop under it."""
    im = ax.imshow(z, cmap=CMAP, vmin=lo, vmax=hi, aspect="equal")
    for i in range(4):
        for j in range(4):
            ink = "white" if (z[i, j] - lo) / (hi - lo) > 0.5 else "#1a1a1a"
            ax.text(j, i - 0.13, f"{z[i, j]:.6f}", ha="center", va="center",
                    color=ink, fontsize=11.5, fontweight="bold")
            ax.text(j, i + 0.2, rf"$t_{{stop}}$ = {t[i, j]:.5f}", ha="center", va="center",
                    color=ink, fontsize=9.5)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(4), [f"{b:g}" for b in AB])
    ax.set_yticks(range(4), [f"{a:g}" for a in AB])
    ax.set_xlabel("b")
    ax.set_ylabel("a")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=11)
    return im


def main():
    d = pd.read_csv(os.path.join(OUT, f"mfpt_96x96_{rm.TAG}.csv"))
    z, t = arr(d, "mfpt"), arr(d, "t_stop")
    lo, hi = nice_limits(z)
    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    im = panel(ax, z, t, lo, hi,
               r"MFPT until $M = 0.01$ per $(a, b)$, with $t_{stop}$ (first step with "
               r"$M \leq 0.01$) in each cell" + "\n" + HEAD + "\n" + SRC)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"MFPT ($M = 0.01$)")
    cb.outline.set_visible(False)
    fig.tight_layout()
    stem = f"heatmap_mfpt_m0.01_96x96_{rm.TAG}"
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), dpi=150)
    plt.close(fig)
    print("written", os.path.join(OUT, stem + ".png"))


if __name__ == "__main__":
    main()
