#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.colors import BoundaryNorm

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from figstyle import MM, REG_COL, REG_ORDER, REG_NAME, mm_rect
from unified import LAT, LON, REGIONS

dom = np.load(ROOT / "data_unified/ref/masks.npz")["primary"]
TR = np.load(ROOT / "data_trend/trends.npz")
W, H = 160.0, 91.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))
EXT = [-125, 170, -45, 54]
LABPOS = {"SAS": (68, 36), "EAS": (104, 46), "WNP": (153, 39), "NAF": (2, 30), "NAM": (-96, 40),
          "SAM": (-62, -38), "SAF": (27, -38), "AUS": (134, -29)}
LABTXT = {r: REG_NAME[r] for r in REG_ORDER}
if REG_NAME["WNP"] == "WN Pacific":
    LABTXT["WNP"] = "WN\nPacific"
lon_e = np.concatenate([LON - 0.9375, [LON[-1] + 0.9375]]); lat_e = np.concatenate([[90], (LAT[:-1] + LAT[1:]) / 2, [-90]])
MAPS = [("holo_on", "Onset, 8.3 ka → 0 ka", 3.0), ("holo_wd", "Withdrawal, 8.3 ka → 0 ka", 3.0),
        ("fut585_on", "Onset, 2015–2099, SSP5-8.5", 30.0), ("fut585_wd", "Withdrawal, 2015–2099, SSP5-8.5", 30.0)]
proj = ccrs.Robinson(central_longitude=20)
MW, MX, MY0 = 77.0, (2.0, 81.0), 5.0
for i, (key, title, lim) in enumerate(MAPS):
    ax = fig.add_axes(mm_rect(fig, MX[i % 2], 0, MW, 10), projection=proj)
    ax.set_extent(EXT, crs=ccrs.PlateCarree())
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); MH = MW * (y1 - y0) / (x1 - x0)
    ax.set_position(mm_rect(fig, MX[i % 2], MY0 + (i // 2) * (MH + 7.0), MW, MH))
    cmap = plt.get_cmap("PuOr_r", 12); norm = BoundaryNorm(np.linspace(-lim, lim, 13), 12)
    f = np.where(dom, TR[key], np.nan)
    pm = ax.pcolormesh(lon_e, lat_e, f, cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), rasterized=True)
    if key.startswith("fut"):
        yy, xx = np.nonzero(dom & (TR[key + "_p"] < 0.05))
        ax.scatter(LON[xx], LAT[yy], s=0.8, c="k", lw=0, transform=ccrs.PlateCarree())
    ax.coastlines(lw=1.0, color="0.65")
    for r, (la0, la1, lo0, lo1) in REGIONS.items():
        xs = [lo0, lo1, lo1, lo0, lo0] if lo0 < lo1 else [lo0 - 360, lo1, lo1, lo0 - 360, lo0 - 360]
        ax.plot(xs, [la0, la0, la1, la1, la0], color="0.3", lw=1.0, ls=(0, (2, 1.5)), transform=ccrs.PlateCarree())
        if i == 0:
            ax.text(*LABPOS[r], LABTXT[r], color=REG_COL[r], fontweight="bold", ha="center", va="center",
                    linespacing=1.0, transform=ccrs.PlateCarree())
    ax.spines["geo"].set_linewidth(1.0); ax.set_title(title, pad=2)
    ax.text(0.0, 1.0, "abcd"[i], transform=ax.transAxes, fontsize=F.FS_PANEL, fontweight="bold", ha="left", va="bottom")
    if i == 3:
        bot_mm = (1 - ax.get_position().y0) * H
cax = fig.add_axes(mm_rect(fig, 40.0, bot_mm + (9.5 if F.NPJ else 8.0), 80.0, 2.6))
cb = fig.colorbar(pm, cax=cax, orientation="horizontal", ticks=np.linspace(-30, 30, 7))
cb.ax.set_xticklabels([f"{v:g}".replace("-", "−") for v in np.linspace(-30, 30, 7)])
PER_KYR, PER_CEN = ("kyr$^{-1}$", "century$^{-1}$") if F.NPJ else ("per kyr", "per 100 yr")
cb.set_label(f"days {PER_CEN} (c, d)", labelpad=1)
cb.ax.tick_params(length=2)
sec = cb.ax.secondary_xaxis("top", functions=(lambda x: x / 10, lambda x: x * 10))
sec.set_xticks(np.linspace(-3, 3, 7)); sec.set_xticklabels([f"{v:g}".replace("-", "−") for v in np.linspace(-3, 3, 7)])
sec.tick_params(length=2)
sec.set_xlabel(f"days {PER_KYR} (a, b)", labelpad=4 if F.NPJ else 2)
cb.ax.text(1.03, 0.5, "later", transform=cb.ax.transAxes, ha="left", va="center")
cb.ax.text(-0.03, 0.5, "earlier", transform=cb.ax.transAxes, ha="right", va="center")
print(f"maps bottom at {bot_mm:.1f} mm of {H} mm")
F.save_exact(fig, HERE / "fig_timingmaps")
print("saved")
