#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from figstyle import MM, FS_PANEL, REG_COL, REG_ORDER, split_axes, panel_label, save_exact, mm_rect, mm_cell, XS, NPJ
from unified import LAT, LON, REGIONS
S = pd.read_csv(ROOT / "tab_ext/series.csv")
RNG = pd.read_csv(ROOT / "tab_range/intensity_range.csv")
RNG = RNG[(RNG.L == 30) & (RNG.step == 30) & (RNG.ev82 == "excl") & (RNG.scn == "ssp585")]
TR = np.load(ROOT / "data_trend/trends.npz"); dom = TR["primary"]
VARS = [("summer_pr", "rain", "Summer rainfall", "%", 4, 60, "BrBG"), ("rx1day", "rx1day", "Rx1day", "%", 2, 40, "BrBG"),
        ("r95ptot", "r95ptot", "R95pTOT", "pp", 1, 20, "BrBG"), ("cdd", "cdd", "CDD", "d", 4, 60, "BrBG_r")]
W, H = 160, 199
fig = plt.figure(figsize=(W * XS * MM, H * MM))
NH, SH = REG_ORDER[:5], REG_ORDER[5:]
SX, SW, SY, SH_, SGAP = (14.0, 93.0), 62.0, (12.0, 50.5), 25.0, 0
for k, (var, _, name, unit, *_r) in enumerate(VARS):
    h, f = split_axes(fig, mm_cell(fig, SX[k % 2], SY[k // 2], SW, SH_))
    for r in REG_ORDER:
        g = S[(S.region == r) & (S.src == "holo")].sort_values("ka")
        h.plot(g.ka, g[var], color=REG_COL[r], lw=0.5, alpha=0.6)
        g = S[(S.region == r) & (S.src == "ssp585")].sort_values("year")
        f.plot(g.year, g[var], color=REG_COL[r], lw=0.5, alpha=0.6)
    for regs, c, lab in ((NH, "#9E1B32", "NH regions"), (SH, "#2C7FB8", "SH regions")):
        g = S[S.region.isin(regs)]
        hh = g[g.src == "holo"].groupby("ka")[var].mean()
        h.plot(hh.index, hh.values, color=c, lw=1.6, label=lab)
        for s, ls in (("ssp585", "-"), ("ssp245", (0, (3, 1.5)))):
            ff = g[g.src == s].groupby("year")[var].mean()
            f.plot(ff.index, ff.values, color=c, lw=1.6, ls=ls)
    for a in (h, f):
        a.axhline(0, color="0.6", lw=0.5)
    if NPJ:
        f.set_xlim(1945, 2124); f.set_xticks([2000, 2100]); f.set_xticks([1950, 2050], minor=True)
        for regs, c, xb in ((NH, "#9E1B32", 2109), (SH, "#2C7FB8", 2117)):
            q = RNG[(RNG.region == ("NH" if regs is NH else "SH")) & (RNG["var"] == var)].iloc[0]
            f.plot([xb, xb], [q.hmin, q.hmax], color=c, lw=3.0, alpha=0.45, solid_capstyle="butt")
            f.plot([xb], [q.fut], marker="o", ms=3.2, color=c, mec=c, ls="none")
    h.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
    h.set_ylabel(f"{name} ({unit})")
    h.set_xlabel("ka BP", labelpad=1); f.set_xlabel("Year CE", labelpad=1)
    panel_label(h, "abcd"[k], x=-0.17, y=1.0)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
hd = [Line2D([], [], color="#9E1B32", lw=1.6), Line2D([], [], color="#2C7FB8", lw=1.6), Line2D([], [], color="0.5", lw=0.5),
      Line2D([], [], color="k", lw=1.2), Line2D([], [], color="k", lw=1.2, ls=(0, (3, 1.5))), Patch(fc="0.88", ec="none")]
labs = ["NH regions, mean", "SH regions, mean", "single region", "SSP5-8.5", "SSP2-4.5", "8.2 ka event"]
if NPJ:
    hd += [Line2D([], [], color="0.45", lw=3.0, alpha=0.6, solid_capstyle="butt"),
           Line2D([], [], color="0.3", marker="o", ms=3.2, ls="none")]
    labs += ["Holocene range of 30-yr means", "2070–2099, SSP5-8.5"]
    fig.legend(hd, labs, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.5 / H), ncol=4, handlelength=1.5,
               handletextpad=0.4, columnspacing=1.2, borderaxespad=0, labelspacing=0.3)
else:
    fig.legend(hd, labs, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.5 / H), ncol=6, handlelength=1.5,
               handletextpad=0.4, columnspacing=0.9, borderaxespad=0)
MINUS = lambda v: f"{v:g}".replace("-", "−")
lon_e = np.concatenate([LON - 0.9375, [LON[-1] + 0.9375]]); lat_e = np.concatenate([[90], (LAT[:-1] + LAT[1:]) / 2, [-90]])
proj = ccrs.Robinson(central_longitude=20)
MW, MX = 64.0, (3.5, 70.0)
MY0 = SY[1] + SH_ + 18.0
PER_KYR, PER_CEN = ("kyr$^{-1}$", "century$^{-1}$") if NPJ else ("per kyr", "per 100 yr")
TTLS = (("8.3 ka → 0 ka (kyr$^{-1}$)", "2015–2099, SSP5-8.5 (century$^{-1}$)") if NPJ
        else ("8.3 ka → 0 ka, per kyr", "2015–2099, SSP5-8.5, per 100 yr"))
for col, ttl in enumerate(TTLS):
    fig.text((MX[col] + MW / 2) / W, 1 - (MY0 - 5.5) / H, ttl, ha="center", va="bottom", fontweight="bold")
for row, (var, key, name, unit, lh, lf, cm) in enumerate(VARS):
    for col, (per, lim) in enumerate((("holo", lh), ("fut585", lf))):
        ax = fig.add_axes(mm_rect(fig, MX[col], 0, MW, 10), projection=proj)
        ax.set_extent([-125, 170, -40, 50], crs=ccrs.PlateCarree())
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); MH = MW * (y1 - y0) / (x1 - x0)
        ax.set_position(mm_rect(fig, MX[col], MY0 + row * (MH + 4.6), MW, MH))
        cmap = plt.get_cmap(cm, 12); norm = BoundaryNorm(np.linspace(-lim, lim, 13), 12)
        pm = ax.pcolormesh(lon_e, lat_e, np.where(dom, TR[f"{per}_{key}"], np.nan), cmap=cmap, norm=norm,
                           transform=ccrs.PlateCarree(), rasterized=True)
        if per == "fut585":
            yy, xx = np.nonzero(dom & (TR[f"{per}_{key}_p"] < 0.05))
            ax.scatter(LON[xx], LAT[yy], s=0.5, c="k", lw=0, transform=ccrs.PlateCarree())
        ax.coastlines(lw=0.5, color="0.6")
        for r, (la0, la1, lo0, lo1) in REGIONS.items():
            xs = [lo0, lo1, lo1, lo0, lo0] if lo0 < lo1 else [lo0 - 360, lo1, lo1, lo0 - 360, lo0 - 360]
            ax.plot(xs, [la0, la0, la1, la1, la0], color="0.3", lw=0.5, ls=(0, (2, 1.5)), transform=ccrs.PlateCarree())
        ax.spines["geo"].set_linewidth(0.5); ax.set_title(name, pad=1.5)
        ax.text(0.0, 1.0, "efghijkl"[row * 2 + col], transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold",
                ha="left", va="bottom")
    pos = ax.get_position()
    l, b, w, hh = mm_rect(fig, 146.0 if NPJ else 147.0, 0, 2.6, 1)
    cax = fig.add_axes([l, pos.y0 + 0.002, w, pos.height - 0.004])
    cb = fig.colorbar(pm, cax=cax, ticks=np.linspace(-lf, lf, 5))
    cb.ax.set_yticklabels([MINUS(v) for v in np.linspace(-lf, lf, 5)])
    cb.ax.tick_params(width=0.5, length=2); cb.set_label(f"{unit} {PER_CEN}", labelpad=2)
    sec = cb.ax.secondary_yaxis("left", functions=(lambda x, a=lh / lf: x * a, lambda x, a=lf / lh: x * a))
    sec.set_yticks(np.linspace(-lh, lh, 5)); sec.set_yticklabels([MINUS(v) for v in np.linspace(-lh, lh, 5)])
    sec.tick_params(width=0.5, length=2); sec.set_ylabel(f"{unit} {PER_KYR}", labelpad=2)
stem = HERE / "fig_intext"
save_exact(fig, stem)
print("saved")
