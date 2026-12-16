#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.colors import BoundaryNorm
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from unified import LAT, LON, REGIONS
dom = np.load(ROOT / "data_unified/ref/masks.npz")["primary"]
R = pd.read_csv(ROOT / "tab_mb/mb_regional.csv")
R = R[(R.period == "ev82") & (R.season == "main")].set_index("region").loc[F.REG_ORDER]
R["rest"] = R.dE + R.dNL + R.dSRF
assert np.allclose(R.dP, R.dTH + R.dDY + R.dTE + R.rest, atol=2e-4)
R["noattr"] = R.dTE.abs() >= np.maximum(R.dTH.abs(), R.dDY.abs())
print(R[["dP", "dTH", "dDY", "dTE", "rest", "noattr"]].round(3).to_string())
Z = np.load(ROOT / "data_mb/maps_ev82.npz")
assert np.allclose(Z["lat"], LAT)
NHm, SHm = [4, 5, 6, 7, 8], [10, 11, 0, 1, 2]


def local_summer(a):
    return np.where((LAT >= 0)[:, None], a[NHm].mean(0), a[SHm].mean(0))


C = {"dP": "k", "dTH": "#d95f02", "dDY": "#1b9e77", "dTE": "0.55", "rest": "#c7b9e3"}
LAB = {"dP": "rainfall change", "dTH": "thermodynamic", "dDY": "dynamic", "dTE": "remainder", "rest": "evaporation, nonlinear, surface pressure"}
W, H = 160, 122
fig = plt.figure(figsize=(W * F.XS * F.MM, H * F.MM))
fig.text(0.5, 1 - 1.5 / H, "8.2 ka event (8.19–8.12 ka) minus pre-event (8.28–8.20 ka), local summer", ha="center",
         va="top", fontweight="bold")
ax = fig.add_axes(F.mm_rect(fig, 17.0, 16.0, 138.0, 36.0))
xs = np.arange(8); bw = 0.15
for j, k in enumerate(("dP", "dTH", "dDY", "dTE", "rest")):
    ax.bar(xs + (j - 2) * bw, R[k].values, bw, color=C[k], label=LAB[k], lw=0)
for i, r in enumerate(F.REG_ORDER):
    if R.loc[r, "noattr"]:
        ax.plot(i - 2 * bw, R.loc[r, "dP"] + np.sign(R.loc[r, "dP"]) * 0.035, marker="x", ms=4.5, mew=1.0, color="k", ls="")
ax.axhline(0, color=F.GREY, lw=0.5); ax.axvline(4.5, color=F.GREY, lw=0.5, ls="--")
ax.set_xticks(xs); ax.set_xticklabels([F.REG_NAME[r] for r in F.REG_ORDER]); ax.tick_params(axis="x", length=0)
ax.set_ylim(-0.25, 0.35); ax.set_yticks([-0.2, 0, 0.2]); ax.set_yticklabels(["−0.2", "0", "0.2"])
ax.set_ylabel("mm day$^{-1}$")
h, l = ax.get_legend_handles_labels()
from matplotlib.lines import Line2D
h.append(Line2D([], [], marker="x", ls="", color="k", ms=4.5, mew=1.0)); l.append("not assigned to either term")
ax.legend(h, l, loc="lower left", ncol=3, bbox_to_anchor=(-0.02, 1.0), handlelength=1.2, handletextpad=0.4,
          columnspacing=1.0, borderaxespad=0.2)
F.panel_label(ax, "a", x=-0.09, y=1.0)
EXT = [-125, 170, -45, 54]
lon_e = np.concatenate([LON - 0.9375, [LON[-1] + 0.9375]]); lat_e = np.concatenate([[90], (LAT[:-1] + LAT[1:]) / 2, [-90]])
proj = ccrs.Robinson(central_longitude=20)
MW, MX, Y0 = 66.0, (3.5, 72.5), 61.0
lim = 0.5
cmap = plt.get_cmap("BrBG", 10); norm = BoundaryNorm(np.linspace(-lim, lim, 11), 10)
for i, (k, title) in enumerate((("dP", "Rainfall change"), ("dTH", "Thermodynamic term"), ("dDY", "Dynamic term"),
                                ("dTE", "Remainder"))):
    m = fig.add_axes(F.mm_rect(fig, MX[i % 2], 0, MW, 10), projection=proj)
    m.set_extent(EXT, crs=ccrs.PlateCarree())
    x0, x1 = m.get_xlim(); y0, y1 = m.get_ylim(); MH = MW * (y1 - y0) / (x1 - x0)
    m.set_position(F.mm_rect(fig, MX[i % 2], Y0 + (i // 2) * (MH + 7.0), MW, MH))
    f = np.where(dom, local_summer(Z[k]), np.nan)
    pm = m.pcolormesh(lon_e, lat_e, f, cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), rasterized=True)
    m.coastlines(lw=0.5, color="0.6")
    for r, (la0, la1, lo0, lo1) in REGIONS.items():
        xb = [lo0, lo1, lo1, lo0, lo0] if lo0 < lo1 else [lo0 - 360, lo1, lo1, lo0 - 360, lo0 - 360]
        m.plot(xb, [la0, la0, la1, la1, la0], color="0.3", lw=0.5, ls=(0, (2, 1.5)), transform=ccrs.PlateCarree())
    m.spines["geo"].set_linewidth(0.5); m.set_title(title, pad=2)
    m.text(0.0, 1.0, "bcde"[i], transform=m.transAxes, fontsize=F.FS_PANEL, fontweight="bold", ha="left", va="bottom")
    if i == 1:
        top = m.get_position().y1
    if i == 3:
        bot = m.get_position().y0
        l_, b_, w_, h_ = F.mm_rect(fig, 142.0, 0, 2.6, 1)
        cax = fig.add_axes([l_, bot + 0.004, w_, top - bot - 0.008])
        cb = fig.colorbar(pm, cax=cax, ticks=np.linspace(-lim, lim, 5))
        cb.ax.set_yticklabels([f"{v:g}".replace("-", "−") for v in np.linspace(-lim, lim, 5)])
        cb.ax.tick_params(width=0.5, length=2); cb.outline.set_linewidth(0.5)
        cb.set_label("mm day$^{-1}$", labelpad=2)
F.save_exact(fig, HERE / "fig_ev82budget")
print("saved")
