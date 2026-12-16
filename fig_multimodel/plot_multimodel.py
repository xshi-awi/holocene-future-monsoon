#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
D = ROOT / "multimodel"
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from figstyle import MM, mm_rect, panel_label

OURS = "AWIESM2 (this study)"
R7 = ["NAM", "NAF", "SAS", "EAS", "SAM", "SAF", "AUS"]
SHORT = {"NAM": "N America", "NAF": "N Africa", "SAS": "S Asia", "EAS": "E Asia", "SAM": "S America",
         "SAF": "S Africa", "AUS": "Australia"}
DAILY = ["MPI-ESM1-2-LR", "IPSL-CM6A-LR", "CESM2", "MRI-ESM2-0", "INM-CM4-8", "AWI-ESM"]
MLAB = {"MPI-ESM1-2-LR": "MPI-ESM1-2-LR", "IPSL-CM6A-LR": "IPSL-CM6A-LR", "CESM2": "CESM2", "MRI-ESM2-0": "MRI-ESM2-0",
        "INM-CM4-8": "INM-CM4-8", "AWI-ESM": "AWI-ESM-1", OURS: "This study"}
RED, BLUE, GREY = "#B2182B", "#2166AC", "0.55"
MINUS = plt.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−"))

L = pd.read_csv(D / "lv_mm.csv")
E = pd.read_csv(D / "excess.csv")
B = pd.read_csv(D / "mb_attrib.csv")

W, H = 160.0, 152.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))


def phase_panel(ax, per, ours, lab):
    x = L[(L.period == per) & (L.model != OURS)]
    rng = np.random.default_rng(1)
    for i, r in enumerate(R7):
        v = x[x.region == r].d_dVE.values
        ax.plot(i + rng.uniform(-0.18, 0.18, len(v)), v, "o", ms=3.2, mfc=GREY, mec="none", zorder=2)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="k", lw=1.6, zorder=3)
        for pp, fc in ours:
            o = L[(L.model == OURS) & (L.period == pp) & (L.region == r)].d_dVE
            if len(o):
                ax.plot(i + 0.36, o.iloc[0], "D", ms=5, mfc=fc, mec=RED, mew=1.0, zorder=4)
    ax.axhline(0, color="0.6", lw=1.0, zorder=1)
    ax.set_xticks(range(len(R7))); ax.set_xticklabels([SHORT[r] for r in R7], rotation=90)
    ax.set_xlim(-0.6, len(R7) - 0.4)
    ax.set_ylabel(lab); ax.yaxis.set_major_formatter(MINUS)


axa = fig.add_axes(mm_rect(fig, 14, 6, 66, 40))
phase_panel(axa, "mh", [("ours_8ka", RED), ("ours_6ka", "white")], "Phase change (days)")
axa.set_title(f"Mid-Holocene, {L[(L.period == 'mh') & (L.model != OURS)].model.nunique()} models", loc="left")
axb = fig.add_axes(mm_rect(fig, 92, 6, 66, 40), sharey=axa)
phase_panel(axb, "ssp585", [("ours_ssp585", RED)], "")
axb.set_title(f"SSP5-8.5, {L[(L.period == 'ssp585') & (L.model != OURS)].model.nunique()} models", loc="left")
axa.set_ylim(-19, 19)
h = [plt.Line2D([], [], ls="none", marker="o", ms=3.2, mfc=GREY, mec="none", label="Model"),
     plt.Line2D([], [], color="k", lw=1.6, label="Median"),
     plt.Line2D([], [], ls="none", marker="D", ms=5, mfc=RED, mec=RED, label="This study, 8 ka or 2070–2099"),
     plt.Line2D([], [], ls="none", marker="D", ms=5, mfc="white", mec=RED, label="This study, 6 ka")]
fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5, 1 - 69 / H), handlelength=1.2, ncol=4, columnspacing=1.2)

axc = fig.add_axes(mm_rect(fig, 14, 82, 66, 44))
m8 = E[E.region == "mean8"].set_index(["model", "period"])
cols = DAILY + [OURS]
for i, m in enumerate(cols):
    hol = [("8ka", -0.12, BLUE), ("6ka", -0.28, "white")] if m == OURS else [("mh", -0.15, BLUE)]
    mk = "D" if m == OURS else "o"
    for pp, dx, fc in hol:
        if (m, pp) in m8.index:
            g = m8.loc[(m, pp)]
            axc.errorbar(i + dx, g.excess, yerr=[[g.excess - g.ci95_lo], [g.ci95_hi - g.excess]], fmt=mk, ms=4,
                         mfc=fc, mec=BLUE, color=BLUE, lw=1.0, capsize=0)
    if (m, "ssp585") in m8.index:
        g = m8.loc[(m, "ssp585")]
        axc.errorbar(i + 0.15, g.excess, yerr=[[g.excess - g.ci95_lo], [g.ci95_hi - g.excess]], fmt=mk,
                     ms=4, mfc=RED, mec=RED, color=RED, lw=1.0, capsize=0)
axc.axhline(0, color="0.6", lw=1.0, zorder=0)
axc.set_xticks(range(len(cols)))
axc.set_xticklabels([MLAB[m] for m in cols], rotation=90)
axc.get_xticklabels()[-1].set_fontweight("bold")
axc.set_xlim(-0.6, len(cols) - 0.4)
axc.set_ylabel("Rx1day minus summer rain (pp)"); axc.yaxis.set_major_formatter(MINUS)
axc.set_title("Extremes relative to mean rainfall", loc="left")

axd = fig.add_axes(mm_rect(fig, 102, 82, 46, 44))
g = B[B.period.isin(["mh", "ssp585", "8ka", "6ka"])].copy()
g["aTH"], g["aDY"] = g.dTH.abs(), g.dDY.abs()
s = g.groupby(["model", "period"])[["aTH", "aDY"]].mean()
for (m, per), r in s.iterrows():
    ours = m == OURS
    col = RED if per == "ssp585" else BLUE
    fc = "white" if per == "6ka" else col
    axd.plot(r.aTH, r.aDY, "D" if ours else "o", ms=4.5 if ours else 3.6, mfc=fc, mec=col, mew=1.0,
             zorder=4 if ours else 3)
axd.set_xscale("log"); axd.set_yscale("log")
lim = (0.06, 2.4)
axd.plot(lim, lim, color="0.4", ls="--", lw=1.0, zorder=1)
axd.set_xlim(lim); axd.set_ylim(lim)
tk = [0.1, 0.2, 0.5, 1, 2]
for ax_ in (axd.xaxis, axd.yaxis):
    ax_.set_major_locator(plt.FixedLocator(tk)); ax_.set_major_formatter(plt.FixedFormatter([f"{t:g}" for t in tk]))
    ax_.set_minor_locator(plt.NullLocator())
axd.set_xlabel("Thermodynamic term (mm day$^{-1}$)")
axd.set_ylabel("Dynamic term (mm day$^{-1}$)")
axd.text(0.07, 1.9, "Dynamic\nlarger", va="top", ha="left")
axd.text(2.2, 0.075, "Thermodynamic\nlarger", va="bottom", ha="right")
axd.set_title("Moisture budget terms", loc="left")

h = [plt.Line2D([], [], ls="none", marker="o", ms=4, mfc=BLUE, mec=BLUE, label="Model, mid-Holocene"),
     plt.Line2D([], [], ls="none", marker="o", ms=4, mfc=RED, mec=RED, label="Model, SSP5-8.5"),
     plt.Line2D([], [], ls="none", marker="D", ms=4, mfc=BLUE, mec=BLUE, label="This study, 8 ka"),
     plt.Line2D([], [], ls="none", marker="D", ms=4, mfc="white", mec=BLUE, label="This study, 6 ka"),
     plt.Line2D([], [], ls="none", marker="D", ms=4, mfc=RED, mec=RED, label="This study, 2070–2099")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(84 / W, 1 - 136.5 / H), ncol=2, handlelength=1.0,
           columnspacing=1.0, borderaxespad=0)

for ax, s_ in ((axa, "a"), (axb, "b"), (axc, "c"), (axd, "d")):
    panel_label(ax, s_, x=-0.02 if ax is not axd else -0.30)
F.save_exact(fig, str(HERE / "fig_multimodel"))
