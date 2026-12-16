#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
D = HERE.parent / "multimodel"
sys.path.insert(0, str(HERE.parent / "data_unified"))
import figstyle as F
from figstyle import MM, mm_rect, panel_label

OURS = "AWIESM2 (this study)"
IDX = ["b17on", "b17wd", "summer_pr", "sdii", "rx1day", "r95ptot"]
ILAB = {"b17on": "Onset", "b17wd": "Withdrawal", "summer_pr": "Summer rain", "sdii": "SDII", "rx1day": "Rx1day",
        "r95ptot": "R95pTOT"}
ROWS = ["MPI-ESM1-2-LR", "IPSL-CM6A-LR", "CESM2", "MRI-ESM2-0", "INM-CM4-8", "AWI-ESM", OURS]
MLAB = {"AWI-ESM": "AWI-ESM-1", OURS: "This study"}
RB = pd.read_csv(D / "range_robust.csv")
SG = pd.read_csv(D / "sigma.csv")
cnt = RB.groupby(["model", "rtype", "index"]).robust.sum()
sg = SG[SG.period == "ssp585"].groupby(["model", "index"]).out2r2.sum()


def grid(kind):
    A = np.full((len(ROWS), len(IDX)), np.nan)
    for i, m in enumerate(ROWS):
        for j, k in enumerate(IDX):
            if kind == "sigma":
                key = (m, k); src = sg
            else:
                rt = {"mhpi": "ka8ka0", "pi_full": "holo"}[kind] if m == OURS else kind
                key = (m, rt, k); src = cnt
            if key in src.index:
                A[i, j] = src.loc[key]
    return A


W, H = 160.0, 62.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))
titles = {"mhpi": "MH and PI, last 100 years", "pi_full": "PI, full length", "sigma": "Outside 2√2 σ$_{30}$"}
axs = []
for n, kind in enumerate(("mhpi", "pi_full", "sigma")):
    ax = fig.add_axes(mm_rect(fig, 22 + n * 46, 7, 40, 4.4 * len(ROWS)))
    A = grid(kind)
    ax.imshow(A, cmap="Reds", vmin=0, vmax=11, aspect="auto")
    for i in range(len(ROWS)):
        for j in range(len(IDX)):
            if np.isfinite(A[i, j]):
                ax.text(j, i, f"{int(A[i, j])}", ha="center", va="center", color="white" if A[i, j] >= 6 else "k")
    ax.set_xticks(range(len(IDX))); ax.set_xticklabels([ILAB[k] for k in IDX], rotation=90)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([MLAB.get(m, m) for m in ROWS] if n == 0 else [])
    if n == 0:
        ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(titles[kind], loc="left")
    axs.append(ax)
for ax, s in zip(axs, "abc"):
    panel_label(ax, s, x=-0.06 if s != "a" else -0.50)
F.save_exact(fig, str(HERE / "fig_mmrange"))
