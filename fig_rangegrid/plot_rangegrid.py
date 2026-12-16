#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from figstyle import MM, REG_COL, REG_ORDER, REG_NAME, mm_rect
from unified import LAT, LON, REGIONS

Z = np.load(ROOT / "tab_range/grid_range.npz", allow_pickle=True)
PANELS = [("rx1day", "ssp585", "Rx1day, SSP5-8.5"), ("sdii", "ssp585", "SDII, SSP5-8.5"),
          ("r95ptot", "ssp585", "R95pTOT, SSP5-8.5"), ("b17on", "ssp585", "Local onset, SSP5-8.5"),
          ("b17wd", "ssp585", "Local withdrawal, SSP5-8.5"), ("rx1day", "ssp245", "Rx1day, SSP2-4.5")]
COL_BELOW, COL_IN, COL_ABOVE = "#8C510A", "0.85", "#01665E"
cmap = ListedColormap([COL_BELOW, COL_IN, COL_ABOVE]); norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], 3)
wlat = np.cos(np.deg2rad(LAT))[:, None] * np.ones((LAT.size, LON.size))
lon_e = np.concatenate([LON - 0.9375, [LON[-1] + 0.9375]]); lat_e = np.concatenate([[90], (LAT[:-1] + LAT[1:]) / 2, [-90]])
proj = ccrs.Robinson(central_longitude=20)
LABPOS = {"SAS": (68, 36), "EAS": (104, 46), "WNP": (153, 39), "NAF": (2, 30), "NAM": (-96, 40),
          "SAM": (-62, -38), "SAF": (27, -38), "AUS": (134, -29)}
LABTXT = {r: REG_NAME[r] for r in REG_ORDER}
if REG_NAME["WNP"] == "WN Pacific":
    LABTXT["WNP"] = "WN\nPacific"

W, H = 160.0, 112.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))
MW, MX, MY0 = 77.0, (2.0, 81.0), 5.0
for i, (var, scn, title) in enumerate(PANELS):
    fl = Z[f"{var}_{scn}_flag"]
    ok = np.isfinite(fl)
    above = 100 * wlat[fl == 1].sum() / wlat[ok].sum(); below = 100 * wlat[fl == -1].sum() / wlat[ok].sum()
    ax = fig.add_axes(mm_rect(fig, MX[i % 2], 0, MW, 10), projection=proj)
    ax.set_extent([-125, 170, -45, 54], crs=ccrs.PlateCarree())
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); MH = MW * (y1 - y0) / (x1 - x0)
    ax.set_position(mm_rect(fig, MX[i % 2], MY0 + (i // 2) * (MH + 6.5), MW, MH))
    ax.pcolormesh(lon_e, lat_e, fl, cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), rasterized=True)
    ax.coastlines(lw=1.0, color="0.55")
    for r, (la0, la1, lo0, lo1) in REGIONS.items():
        xs = [lo0, lo1, lo1, lo0, lo0] if lo0 < lo1 else [lo0 - 360, lo1, lo1, lo0 - 360, lo0 - 360]
        ax.plot(xs, [la0, la0, la1, la1, la0], color="0.25", lw=1.0, ls=(0, (2, 1.5)), transform=ccrs.PlateCarree())
        if i == 0:
            ax.text(*LABPOS[r], LABTXT[r], color=REG_COL[r], fontweight="bold", ha="center", va="center",
                    linespacing=1.0, transform=ccrs.PlateCarree())
    ax.spines["geo"].set_linewidth(1.0)
    ax.set_title(f"{title}  (above {above:.0f}%, below {below:.0f}%)", pad=2)
    ax.text(0.0, 1.0, "abcdef"[i], transform=ax.transAxes, fontsize=F.FS_PANEL, fontweight="bold", ha="left", va="bottom")
    print(f"{var:8s} {scn}: above {above:.1f}%  below {below:.1f}%")
    if i == 5:
        bot_mm = (1 - ax.get_position().y0) * H
hd = [Patch(fc=COL_ABOVE, ec="none", label="2070–2099 above the Holocene range (larger, or later)"),
      Patch(fc=COL_IN, ec="none", label="inside the range"),
      Patch(fc=COL_BELOW, ec="none", label="below the range (smaller, or earlier)")]
fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - (bot_mm + 2.5) / H), ncol=3, borderaxespad=0,
           handlelength=1.4, columnspacing=1.4)
print(f"maps bottom {bot_mm:.1f} mm")
F.save_exact(fig, HERE / "fig_rangegrid")
print("saved")
