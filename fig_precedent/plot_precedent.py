#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from figstyle import MM, REG_COL, REG_ORDER, REG_NAME, mm_rect

SCN = sys.argv[1] if len(sys.argv) > 1 else "ssp585"
assert SCN in ("ssp585", "ssp245")
FUT = {"ssp585": "fut585", "ssp245": "fut245"}[SCN]
SCN_LAB = {"ssp585": "SSP5-8.5", "ssp245": "SSP2-4.5"}[SCN]
TR = ROOT / "tab_range"
D = pd.read_csv(TR / "direction.csv").set_index(["region", "var"])
EX = pd.read_csv(TR / "excess.csv")
EX = EX[(EX["index"] == "rx1day") & (EX.region.isin(REG_ORDER))].set_index(["region", "period"])
T0 = pd.read_csv(TR / "timing_range.csv"); T0 = T0[(T0.frame == "dVE") & (T0.scn == SCN)]
I0 = pd.read_csv(TR / "intensity_range.csv"); I0 = I0[I0.scn == SCN]
ROBUST = {k: g.groupby(["region", "var"]).outside.all() for k, g in (("T", T0), ("I", I0))}
T = T0[(T0.L == 30) & (T0.step == 30) & (T0.ev82 == "excl")].set_index(["region", "var"])
I = I0[(I0.L == 30) & (I0.step == 30) & (I0.ev82 == "excl")].set_index(["region", "var"])
ROB = {"consensus", "majority"}
MINUS = plt.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−"))

W, H = 160.0, 137.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))
MS = 4.2


def quad(ax, lim):
    (x0, x1), (y0, y1) = lim
    ax.fill_between([x0, 0], 0, y1, color="0.92", lw=0, zorder=0)
    ax.fill_between([0, x1], y0, 0, color="0.92", lw=0, zorder=0)
    ax.axhline(0, color="0.6", lw=1.0, zorder=1); ax.axvline(0, color="0.6", lw=1.0, zorder=1)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.text(0.03, 0.97, "opposite", transform=ax.transAxes, ha="left", va="top", color="0.4")
    ax.text(0.97, 0.03, "opposite", transform=ax.transAxes, ha="right", va="bottom", color="0.4")
    ax.xaxis.set_major_formatter(MINUS); ax.yaxis.set_major_formatter(MINUS)


PY, PH = 14.0, 40.0
ax = fig.add_axes(mm_rect(fig, 20.0, PY, 56.0, PH))
quad(ax, ((-15, 9), (-10, 14)))
for r in REG_ORDER:
    for var, mk in (("on_dVE", "o"), ("wd_dVE", "^")):
        q = D.loc[(r, var)]
        rob = (q.holo_verdict in ROB) and (q[f"{FUT}_verdict"] in ROB)
        ax.plot(q.holo_median, q[f"{FUT}_median"], marker=mk, ms=MS, ls="none", mec=REG_COL[r],
                mfc=REG_COL[r] if rob else "none", mew=1.0, zorder=3)
ax.set_xlabel("8 ka minus 0 ka (days)", labelpad=1); ax.set_ylabel(f"2070–2099 minus 0 ka (days)", labelpad=1)
ax.set_title("Onset and withdrawal", pad=3)
ax.legend(handles=[Line2D([], [], marker="o", ms=MS, ls="none", mec="0.3", mfc="0.3", label="onset"),
                   Line2D([], [], marker="^", ms=MS, ls="none", mec="0.3", mfc="0.3", label="withdrawal")],
          loc="lower left", borderaxespad=0.3, handletextpad=0.2, labelspacing=0.2, frameon=False)
ax.text(-0.25, 1.0, "a", transform=ax.transAxes, fontsize=F.FS_PANEL, fontweight="bold", ha="left", va="bottom")
ax = fig.add_axes(mm_rect(fig, 104.0, PY, 44.0, PH))
lim = (-25, 40)
ax.plot(lim, lim, color="k", lw=1.0, ls=(0, (3, 1.5)), zorder=1)
ax.axhline(0, color="0.6", lw=1.0, zorder=0); ax.axvline(0, color="0.6", lw=1.0, zorder=0)
for r in REG_ORDER:
    for per, fill in (("holo", False), (SCN, True)):
        q = EX.loc[(r, per)]
        ax.plot(q.d_summer_pr, q.d_index, marker="o", ms=MS, ls="none", mec=REG_COL[r],
                mfc=REG_COL[r] if fill else "none", mew=1.0, zorder=3)
ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_xticks([-20, 0, 20, 40]); ax.set_yticks([-20, 0, 20, 40])
ax.xaxis.set_major_formatter(MINUS); ax.yaxis.set_major_formatter(MINUS)
ax.text(31, 33, "1:1", ha="right", va="bottom", color="k")
ax.set_xlabel("Summer rainfall change (%)", labelpad=1); ax.set_ylabel("Rx1day change (%)", labelpad=1)
ax.set_title("Heaviest day and season", pad=3)
ax.legend(handles=[Line2D([], [], marker="o", ms=MS, ls="none", mec="0.3", mfc="none", label="8 ka"),
                   Line2D([], [], marker="o", ms=MS, ls="none", mec="0.3", mfc="0.3", label=f"2070–2099")],
          loc="lower right", borderaxespad=0.3, handletextpad=0.2, labelspacing=0.2, frameon=False)
ax.text(-0.25, 1.0, "b", transform=ax.transAxes, fontsize=F.FS_PANEL, fontweight="bold", ha="left", va="bottom")
hd = [Line2D([], [], marker="o", ms=MS, ls="none", mec=REG_COL[r], mfc=REG_COL[r], label=REG_NAME[r]) for r in REG_ORDER]
fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.8 / H), ncol=8, borderaxespad=0,
           handletextpad=0.15, columnspacing=0.9)
fig.text(0.5, 1 - 5.6 / H, f"Filled symbols in a: consensus or majority in both periods.  "
         f"Future: {SCN_LAB}.", ha="center", va="top")

Y2, H2 = 73.0, 47.0
X2, G2 = 20.0, 3.0
W2 = (157.0 - X2 - 5 * G2) / 6
VARS = [("T", "on", "Onset\n(days)", (-24, 22)), ("T", "wd", "Withdrawal\n(days)", (-16, 16)),
        ("I", "summer_pr", "Summer\nrainfall (%)", (-26, 16)), ("I", "sdii", "SDII\n(%)", (-9, 16)),
        ("I", "rx1day", "Rx1day\n(%)", (-10, 40)), ("I", "r95ptot", "R95pTOT\n(pp)", (-6, 16))]
for k, (src, var, ttl, xl) in enumerate(VARS):
    ax = fig.add_axes(mm_rect(fig, X2 + k * (W2 + G2), Y2, W2, H2))
    tab = T if src == "T" else I
    ax.axvline(0, color="0.6", lw=1.0, zorder=0)
    ax.axhline(4.5, color="0.5", lw=1.0, ls="--", zorder=0)
    nout = 0
    for i, r in enumerate(REG_ORDER):
        q = tab.loc[(r, var)]
        ax.plot([q.hmin, q.hmax], [i, i], color=REG_COL[r], lw=4.5, alpha=0.35, solid_capstyle="butt", zorder=2)
        rob = bool(ROBUST[src][(r, var)])
        marginal = bool(q.outside) and not rob
        ax.plot(q.fut, i, marker="o", ms=MS, ls="none", mec=REG_COL[r], mfc="none" if marginal else REG_COL[r],
                mew=1.0, zorder=3)
        nout += rob
    ax.set_ylim(7.6, -1.6); ax.set_xlim(*xl)
    ax.xaxis.set_major_formatter(MINUS)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3, steps=[1, 2, 5, 10]))
    ax.set_title(ttl, pad=3)
    ax.text(0.97, 0.985, f"{nout}/8", transform=ax.transAxes, ha="right", va="top")
    if k == 0:
        ax.set_yticks(range(8)); ax.set_yticklabels([REG_NAME[r] for r in REG_ORDER])
        for t, r in zip(ax.get_yticklabels(), REG_ORDER):
            t.set_color(REG_COL[r]); t.set_fontweight("bold")
        ax.text(-0.9, 1.0, "c", transform=ax.transAxes, fontsize=F.FS_PANEL, fontweight="bold", ha="left", va="bottom")
    else:
        ax.set_yticks(range(8)); ax.tick_params(labelleft=False)
hd = [Line2D([], [], color="0.45", lw=4.5, alpha=0.5, solid_capstyle="butt", label="Holocene range of 30-yr means"),
      Line2D([], [], marker="o", ms=MS, ls="none", mec="0.3", mfc="0.3", label=f"2070–2099, {SCN_LAB}"),
      Line2D([], [], marker="o", ms=MS, ls="none", mec="0.3", mfc="none", label="outside for 30-yr windows only"),
      Line2D([], [], ls="none", label="n/8 = regions outside for every window choice")]
fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - (Y2 + H2 + 7.0) / H), ncol=2, borderaxespad=0,
           handletextpad=0.4, columnspacing=1.6, handlelength=1.8, labelspacing=0.3)
F.save_exact(fig, HERE / ("fig_precedent" if SCN == "ssp585" else "fig_precedent_ssp245"))
print("saved")
