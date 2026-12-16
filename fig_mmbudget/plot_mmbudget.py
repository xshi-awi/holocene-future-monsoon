#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data_unified"))
import figstyle as F
from figstyle import MM, mm_rect, panel_label

OURS = "AWIESM2 (this study)"
R8 = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
SHORT = {"SAS": "S Asia", "EAS": "E Asia", "WNP": "WN Pacific", "NAF": "N Africa", "NAM": "N America",
         "SAM": "S America", "SAF": "S Africa", "AUS": "Australia"}
MODELS = ["AWI-ESM", "CESM2", "FGOALS-f3-L", "GISS-E2-1-G", "INM-CM4-8", "IPSL-CM6A-LR", "MIROC-ES2L", "MPI-ESM1-2-LR",
          "MRI-ESM2-0", "NESM3", "NorESM1-F"]
A = pd.read_csv(HERE.parent / "multimodel" / "mb_attrib.csv")
CM = ListedColormap(["0.85", "#92C5DE", "#F4A582"])
MINUS = lambda v: f"{v:+.1f}".replace("-", "−").replace("+", "")

W, H = 160.0, 84.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))


def panel(ax, rows, title):
    Z = np.full((len(rows), len(R8)), np.nan); T = [[""] * len(R8) for _ in rows]
    for i, (m, per, _) in enumerate(rows):
        g = A[(A.model == m) & (A.period == per)].set_index("region")
        for j, r in enumerate(R8):
            if r not in g.index:
                continue
            x = g.loc[r]
            Z[i, j] = 0 if not x.attr else (1 if abs(x.dDY) > abs(x.dTH) else 2)
            if x.attr:
                T[i][j] = MINUS(x.dDY if Z[i, j] == 1 else x.dTH)
    ax.imshow(np.ma.masked_invalid(Z), cmap=CM, vmin=-0.5, vmax=2.5, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(R8)):
            if T[i][j]:
                ax.text(j, i, T[i][j], ha="center", va="center")
    ax.set_xticks(range(len(R8))); ax.set_xticklabels([SHORT[r] for r in R8], rotation=90)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab for _, _, lab in rows])
    for t, (m, _, _) in zip(ax.get_yticklabels(), rows):
        if m == OURS:
            t.set_fontweight("bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left")


LAB = {"AWI-ESM": "AWI-ESM-1"}
rows_a = [(m, "mh", LAB.get(m, m)) for m in MODELS] + [(OURS, "8ka", "This study, 8 ka"), (OURS, "6ka", "This study, 6 ka")]
rows_b = [(m, "ssp585", LAB.get(m, m)) for m in MODELS if not A[(A.model == m) & (A.period == "ssp585")].empty] + \
         [(OURS, "ssp585", "This study")]
axa = fig.add_axes(mm_rect(fig, 24, 6, 54, 4.2 * len(rows_a)))
panel(axa, rows_a, "Holocene")
axb = fig.add_axes(mm_rect(fig, 104, 6, 54, 4.2 * len(rows_b)))
panel(axb, rows_b, "SSP5-8.5, 2070–2099")
h = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="none") for c in ("#92C5DE", "#F4A582", "0.85")]
fig.legend(h, ["Dynamic term larger", "Thermodynamic term larger", "Not attributed"], loc="lower right",
           bbox_to_anchor=(1 - 2 / W, 1 - (6 + 4.2 * len(rows_b) + 30) / H), ncol=1, handlelength=1.2)
panel_label(axa, "a", x=-0.40); panel_label(axb, "b", x=-0.40)
F.save_exact(fig, str(HERE / "fig_mmbudget"))
