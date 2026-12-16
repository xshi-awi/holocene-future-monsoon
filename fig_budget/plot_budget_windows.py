#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from figstyle import MM, REG_ORDER, REG_NAME, panel_label
from unified import LAT, LON
T = pd.read_csv(ROOT / "tab_mb/mb_regional.csv"); T = T[T.season == "main"].set_index(["period", "region"])
dom = np.load(ROOT / "data_unified/ref/masks.npz")["primary"]
NHm, SHm = [4, 5, 6, 7, 8], [10, 11, 0, 1, 2]


def local_summer(a):
    nh = a[NHm].mean(0); sh = a[SHm].mean(0)
    return np.where((LAT >= 0)[:, None], nh, sh)


def smooth(f):
    g = (np.roll(f, 1, 1) + 2 * f + np.roll(f, -1, 1)) / 4
    h = g.copy(); h[1:-1] = (g[:-2] + 2 * g[1:-1] + g[2:]) / 4
    return h


TERMS = [("dE", "Evaporation", "#9e9ac8"), ("dTH", "Thermodynamic", "#d95f02"), ("dDY", "Dynamic", "#1b9e77"),
         ("nl", "Nonlinear + surface pressure", "#e6ab02"), ("dTE", "Remainder (eddies + sampling)", "0.55")]
SAMP = {"fut585": "fut585r", "fut245": "fut245r"}
W, H = 160.0, 206.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))
PER = [("holo", "8 ka − 0 ka"), ("fut585", "SSP5-8.5, 2070–2099 − 0 ka"),
       ("fut245", "SSP2-4.5, 2070–2099 − 0 ka")]
YB, HB, DB = 19.0, 30.0, 41.0
for k, (per, title) in enumerate(PER):
    ax = fig.add_axes(F.mm_rect(fig, 14.0, YB + k * DB, W - 15.0, HB))
    w = 0.15
    for i, r in enumerate(REG_ORDER):
        q = T.loc[(per, r)]
        bad = abs(q.dTE) >= max(abs(q.dTH), abs(q.dDY))
        vals = {"dE": q.dE, "dTH": q.dTH, "dDY": q.dDY, "nl": q.dNL + q.dSRF, "dTE": q.dTE}
        for j, (t, lab, c) in enumerate(TERMS):
            ax.bar(i + (j - 2) * w, vals[t], w, color=c, alpha=0.35 if bad else 1.0, hatch="//////" if bad else None,
                   edgecolor="0.3" if bad else c, lw=0.5)
        ax.bar(i, q.dP, 5 * w + 0.05, fill=False, edgecolor="k", lw=0.9)
        for j, t in ((1, "dTH"), (2, "dDY")):
            ax.plot(i + (j - 2) * w, q[f"{t}_lev"], "o", ms=2.8, mfc="white", mec="k", mew=0.5, zorder=5)
        if per in SAMP:
            qs, qe = T.loc[(SAMP[per] + "_spim", r)], T.loc[(SAMP[per], r)]
            for j, t in ((1, "dTH"), (2, "dDY"), (4, "dTE")):
                d = qs[t] - qe[t]
                ax.plot([i + (j - 2) * w] * 2, [vals[t], vals[t] + d], color="k", lw=0.6, zorder=6)
                ax.plot(i + (j - 2) * w, vals[t] + d, "_", color="k", ms=3.5, mew=0.6, zorder=6)
    ax.axhline(0, color="0.5", lw=0.5); ax.axvline(4.5, color="0.6", lw=0.5, ls="--")
    ax.set_xticks(range(len(REG_ORDER))); ax.set_xticklabels([REG_NAME[r] for r in REG_ORDER])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 7.55); ax.set_ylim(-2.3 if k else -1.0, 1.8 if k else 1.5)
    ax.set_ylabel("mm day$^{-1}$", labelpad=1); ax.set_title(title, loc="left", pad=2)
    panel_label(ax, "abc"[k], x=-0.06, y=1.02)
H1 = [plt.Rectangle((0, 0), 1, 1, fill=False, ec="k", lw=0.9, label="Rainfall change")]
H1 += [plt.Rectangle((0, 0), 1, 1, fc=c, ec=c, lw=0.5, label=lab) for t, lab, c in TERMS]
H1 += [Line2D([], [], ls="", marker="o", ms=2.8, mfc="w", mec="k", mew=0.5, label="Level-by-level variant"),
       Line2D([], [], color="k", lw=0.6, marker="_", ms=3.5, label="Sampling sensitivity (SSP)"),
       plt.Rectangle((0, 0), 1, 1, fc="0.85", ec="0.3", hatch="//////", lw=0.5, label="Not attributed")]
fig.legend(handles=H1, loc="upper left", bbox_to_anchor=(1.0 / W, 1 - 1.0 / H), ncol=3, handlelength=1.4,
           columnspacing=1.0, borderaxespad=0, labelspacing=0.25)
cmap = plt.get_cmap("BrBG", 12); norm = BoundaryNorm(np.linspace(-3, 3, 13), 12)
YM, WM = YB + 2 * DB + HB + 13.0, 69.0
HM = WM / 3.069
for row, per in enumerate(("holo", "fut585")):
    z = np.load(ROOT / f"data_mb/maps_{per}.npz")
    for col, (t, lab) in enumerate((("dTH", "Thermodynamic"), ("dDY", "Dynamic"))):
        a = fig.add_axes(F.mm_rect(fig, 4.0 + col * (WM + 4.0), YM + row * (HM + 7.5), WM, HM),
                         projection=ccrs.Robinson(central_longitude=20))
        a.set_extent([-125, 170, -40, 45], crs=ccrs.PlateCarree())
        f, lo = add_cyclic_point(smooth(local_summer(z[t])), coord=LON)
        pm = a.pcolormesh(lo, LAT, f, cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), rasterized=True,
                          shading="nearest")
        m, lo2 = add_cyclic_point(dom.astype(float), coord=LON)
        a.contour(lo2, LAT, m, levels=[0.5], colors="k", linewidths=0.5, transform=ccrs.PlateCarree())
        a.coastlines(lw=0.5, color="0.45"); a.spines["geo"].set_linewidth(0.5)
        a.set_title(f"{lab}, {'8 ka − 0 ka' if per == 'holo' else 'SSP5-8.5 − 0 ka'}", pad=2)
        panel_label(a, "defg"[row * 2 + col], x=0.0, y=1.02)
cax = fig.add_axes(F.mm_rect(fig, 4.0 + 2 * WM + 6.0, YM + 1.0, 2.4, 2 * HM + 5.5))
cb = fig.colorbar(pm, cax=cax, ticks=np.arange(-3, 4)); cb.set_label("mm day$^{-1}$ (local summer)")
cb.ax.tick_params(width=0.5, length=2.0); cb.outline.set_linewidth(0.5)
F.save_exact(fig, HERE / "fig_budget_windows")
print("saved")
