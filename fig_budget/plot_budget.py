#!/usr/bin/env python3
from scipy import stats
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from figstyle import MM, FS_PANEL, REG_COL, REG_ORDER, REG_NAME, split_axes, panel_label, save_exact, mm_rect, mm_cell, XS, NPJ
from unified import LAT, LON, REGIONS
H_ = pd.read_csv(ROOT / "tab_mb/mb_series_holo.csv"); F = pd.read_csv(ROOT / "tab_mb/mb_series_fut.csv")
MH = np.load(ROOT / "data_mb/series_maps_holo.npz"); MF = np.load(ROOT / "data_mb/series_maps_fut.npz")
dom = np.load(ROOT / "data_unified/ref/masks.npz")["primary"]
C = {"dP": "k", "dTH": "#d95f02", "dDY": "#1b9e77", "dTE": "0.55"}


def trend_p(xs, ys):
    X = np.asarray(xs, float); Y = np.stack(ys); n = len(X); Xa = X - X.mean(); Sxx = (Xa ** 2).sum()
    b = np.tensordot(Xa, Y - Y.mean(0), 1) / Sxx
    res = Y - Y.mean(0) - b * Xa[:, None, None]
    r1 = (res[1:] * res[:-1]).mean(0) / (res ** 2).mean(0)
    ne = np.where(r1 > 0, n * (1 - r1) / (1 + r1), n).clip(3, n)
    se = np.sqrt((res ** 2).sum(0) / (ne - 2) / Sxx)
    return b, 2 * stats.t.sf(np.abs(b / se), ne - 2)


HC = [1500] + list(range(1700, 9800, 100))
TRM = {}
for i, k in ((1, "dTH"), (2, "dDY")):
    ys = [MH[f"holo_{c}"][i] if c != 9700 else np.zeros_like(MH["holo_1500"][i]) for c in HC]
    b, pv = trend_p([c + 50 for c in HC], ys); TRM[f"holo_{k}"] = 1000 * b; TRM[f"holo_{k}_p"] = pv
    fw = list(range(2020, 2071, 10))
    TRM[f"ssp585_{k}"] = 100 * trend_p([y + 14.5 for y in fw], [MF[f"ssp585_{y}"][i] for y in fw])[0]
W, H = 160, 180
fig = plt.figure(figsize=(W * XS * MM, H * MM))
SX, SW, SY0, SHh, SP = (15.0, 90.5), 64.5, 15.5, 18.5, 25.0
for i, r in enumerate(REG_ORDER):
    h, f = split_axes(fig, mm_cell(fig, SX[i % 2], SY0 + (i // 2) * SP, SW, SHh))
    g = H_[H_.region == r].sort_values("x")
    for k in ("dTE", "dDY", "dTH", "dP"):
        h.plot(g.x, g[k], color=C[k], lw=1.3 if k == "dP" else 0.9, ls=(0, (2, 1)) if k == "dTE" else "-")
    bad = g[(g.dTE.abs() >= np.maximum(g.dTH.abs(), g.dDY.abs()))]
    h.plot(bad.x, bad.dP, "x", color="0.3", ms=3.5, mew=0.8, zorder=5)
    for s, ls in (("ssp585", "-"), ("ssp245", (0, (3, 1.5)))):
        gg = F[(F.region == r) & (F.src == s)].sort_values("x")
        for k in ("dTE", "dDY", "dTH", "dP"):
            if s == "ssp245" and k == "dTE":
                continue
            f.plot(gg.x, gg[k], color=C[k], lw=(1.3 if k == "dP" else 0.9) * (1 if s == "ssp585" else 0.8),
                   ls=(0, (2, 1)) if k == "dTE" else ls)
        bad = gg[(gg.dTE.abs() >= np.maximum(gg.dTH.abs(), gg.dDY.abs()))]
        f.plot(bad.x, bad.dP, "x", color="0.3", ms=3.5, mew=0.8, zorder=5)
    for a in (h, f):
        a.axhline(0, color="0.7", lw=0.5)
    h.yaxis.set_major_locator(plt.MaxNLocator(4))
    h.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
    if i >= 6:
        h.set_xlabel("ka BP", labelpad=1); f.set_xlabel("Year CE", labelpad=1)
    else:
        h.tick_params(labelbottom=False); f.tick_params(labelbottom=False)
    if i % 2 == 0:
        h.set_ylabel("mm day$^{-1}$")
    h.set_title(REG_NAME[r], loc="left", color=REG_COL[r], fontweight="bold", pad=2)
    panel_label(h, "abcdefgh"[i], x=-0.12 if i % 2 == 0 else -0.09, y=1.0)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
L_ = {k: Line2D([], [], color=C[k], lw=1.2, ls=(0, (2, 1)) if k == "dTE" else "-") for k in ("dP", "dTH", "dDY", "dTE")}
lg1 = fig.legend([L_[k] for k in ("dP", "dTH", "dDY", "dTE")],
                 ["rainfall change", "thermodynamic", "dynamic", "remainder (eddies + sampling)"],
                 loc="upper center", ncol=4, handlelength=1.8, columnspacing=1.4, bbox_to_anchor=(0.5, 1 - 0.5 / H),
                 borderaxespad=0)
fig.legend([Line2D([], [], color="k", lw=1, ls=(0, (3, 1.5))), Line2D([], [], ls="", marker="x", color="0.3", ms=4, mew=0.8),
            Patch(fc="0.88", ec="none")],
           ["SSP2-4.5", "remainder ≥ larger of the two terms (not attributed)", "8.2 ka event"],
           loc="upper center", ncol=3, handlelength=1.8, columnspacing=1.4, bbox_to_anchor=(0.5, 1 - 5.0 / H),
           borderaxespad=0)
lon_e = np.concatenate([LON - 0.9375, [LON[-1] + 0.9375]]); lat_e = np.concatenate([[90], (LAT[:-1] + LAT[1:]) / 2, [-90]])
proj = ccrs.Robinson(central_longitude=20)
MW, MX = 62.0, (3.5, 68.0)
MY0 = SY0 + 3 * SP + SHh + 17.0
PER_KYR, PER_CEN = ("kyr$^{-1}$", "century$^{-1}$") if NPJ else ("per kyr", "per 100 yr")
TTLS = (("8.3 ka → 0 ka (kyr$^{-1}$)", "2020–2099, SSP5-8.5 (century$^{-1}$)") if NPJ
        else ("8.3 ka → 0 ka, per kyr", "2020–2099, SSP5-8.5, per 100 yr"))
for col, ttl in enumerate(TTLS):
    fig.text((MX[col] + MW / 2) / W, 1 - (MY0 - 5.5) / H, ttl, ha="center", va="bottom", fontweight="bold")
for row, (k, name) in enumerate((("dTH", "Thermodynamic term"), ("dDY", "Dynamic term"))):
    for col, (src, key, lim) in enumerate(((MH, f"holo_{k}", 0.3), (MF, f"ssp585_{k}", 3.0))):
        ax = fig.add_axes(mm_rect(fig, MX[col], 0, MW, 10), projection=proj)
        ax.set_extent([-125, 170, -40, 50], crs=ccrs.PlateCarree())
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); MHt = MW * (y1 - y0) / (x1 - x0)
        ax.set_position(mm_rect(fig, MX[col], MY0 + row * (MHt + 4.6), MW, MHt))
        cmap = plt.get_cmap("BrBG", 12); norm = BoundaryNorm(np.linspace(-lim, lim, 13), 12)
        pm = ax.pcolormesh(lon_e, lat_e, np.where(dom, TRM[key], np.nan), cmap=cmap, norm=norm,
                           transform=ccrs.PlateCarree(), rasterized=True)
        if key + "_p" in TRM:
            yy, xx = np.nonzero(dom & (TRM[key + "_p"] < 0.05))
            ax.scatter(LON[xx], LAT[yy], s=0.5, c="k", lw=0, transform=ccrs.PlateCarree())
        for r, (la0, la1, lo0, lo1) in REGIONS.items():
            xs = [lo0, lo1, lo1, lo0, lo0] if lo0 < lo1 else [lo0 - 360, lo1, lo1, lo0 - 360, lo0 - 360]
            ax.plot(xs, [la0, la0, la1, la1, la0], color="0.3", lw=0.5, ls=(0, (2, 1.5)), transform=ccrs.PlateCarree())
        ax.coastlines(lw=0.5, color="0.6"); ax.spines["geo"].set_linewidth(0.5)
        ax.set_title(name, pad=1.5)
        ax.text(0.0, 1.0, "ijkl"[row * 2 + col], transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold",
                ha="left", va="bottom")
        if row == 0 and col == 0:
            top = ax.get_position().y1
y0 = ax.get_position().y0
l, b, w, hh = mm_rect(fig, 145.0, 0, 2.6, 1)
cax = fig.add_axes([l, y0 + 0.004, w, top - y0 - 0.008])
MINUS = lambda v: f"{v:g}".replace("-", "−")
cb = fig.colorbar(pm, cax=cax, ticks=np.linspace(-3, 3, 5)); cb.ax.tick_params(width=0.5, length=2)
cb.ax.set_yticklabels([MINUS(v) for v in np.linspace(-3, 3, 5)])
cb.set_label(f"mm day$^{{-1}}$ {PER_CEN} (j, l)", labelpad=2)
sec = cb.ax.secondary_yaxis("left", functions=(lambda x: x * 0.1, lambda x: x * 10))
sec.set_yticks(np.linspace(-0.3, 0.3, 5)); sec.set_yticklabels([MINUS(v) for v in np.linspace(-0.3, 0.3, 5)])
sec.tick_params(width=0.5, length=2)
sec.set_ylabel(f"mm day$^{{-1}}$ {PER_KYR} (i, k)", labelpad=2)
save_exact(fig, HERE / "fig_budget")
print("saved")
