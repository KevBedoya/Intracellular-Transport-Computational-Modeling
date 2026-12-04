"""MFPT until M = 0.01, N = 8 (left) beside N = 16 (right), on one shared log colour scale.

    June-2026/.venv/bin/python results/2026-11-28_mfpt-ab-grid-96x96_v1000_N16/scripts/heatmap_mfpt_N8_vs_N16.py

Reads ../mfpt_96x96_v1000_N16.csv and the sister run's
../../2026-11-28_mfpt-ab-grid-96x96_v1000_N8/mfpt_96x96_v1000_N8.csv. Panels as in
heatmap_mfpt.py. Writes ../heatmap_mfpt_m0.01_N8_vs_N16_96x96_v1000.png
and .pdf.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heatmap_mfpt as hm

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

DIR8 = os.path.join(os.path.dirname(hm.OUT), "2026-11-28_mfpt-ab-grid-96x96_v1000_N8")


def main():
    runs = [(8, DIR8, pd.read_csv(os.path.join(DIR8, "mfpt_96x96_v1000_N8.csv"))),
            (16, hm.OUT, pd.read_csv(os.path.join(hm.OUT, f"mfpt_96x96_{hm.rm.TAG}.csv")))]
    zs = [(n, hm.arr(d, "mfpt"), hm.arr(d, "t_stop")) for n, _, d in runs]
    norm = LogNorm(*hm.log_limits(np.concatenate([z.ravel() for _, z, _ in zs])))
    fig, axes = plt.subplots(1, 2, figsize=(20, 9.2))
    for ax, (n, z, t) in zip(axes, zs):
        im = hm.panel(ax, z, t, norm, f"N = {n} evenly spaced")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label(r"MFPT ($M = 0.01$), log scale")
    cb.outline.set_visible(False)
    fig.suptitle(r"MFPT until $M = 0.01$ per $(a, b)$, with $t_{stop}$ in each cell;  "
                 r"96x96, v = 1000, centred initial condition" + "\n" + hm.SRC, fontsize=12)
    stem = "heatmap_mfpt_m0.01_N8_vs_N16_96x96_v1000"
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(hm.OUT, f"{stem}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("written", os.path.join(hm.OUT, stem + ".png"))


if __name__ == "__main__":
    main()
