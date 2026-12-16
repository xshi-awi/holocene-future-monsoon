#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.colors import BoundaryNorm
from scipy import stats
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified")); sys.path.insert(0, str(ROOT / "data_regdef"))
import figstyle as F
from unified import LAT, LON, REGIONS, FRAME_OFF
from orbit import ve
DU = ROOT / "data_unified"
dom = np.load(DU / "ref/masks.npz")["primary"]
EV, PRE = (1610, 1680), (1520, 1600)


def local(var):
    ys, out = [], []
    for c in (1500, 1600):
        z = np.load(DU / f"out_holo/local_{c}.npz")
        ys.append(z["years"]); a = z[var].astype("f4")
        if var in ("b17on", "b17wd"):
            a[a == -999] = np.nan
        out.append(a)
    ys = np.concatenate(ys); a = np.concatenate(out, 0)
    if var in ("b17on", "b17wd"):
        a = a + FRAME_OFF[None].astype("f4") - np.array([ve(int(y), False) for y in ys], "f4")[:, None, None]
    return ys, a


def neff(x):
    xa = x - np.nanmean(x, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = np.nansum(xa[1:] * xa[:-1], 0) / np.nansum(xa * xa, 0)
    n = np.isfinite(x).sum(0).astype("f8")
    ne = np.where(r1 > 0, n * (1 - r1) / (1 + r1), n)
    return np.clip(ne, 2, np.maximum(n, 2)), n


def welch(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        na, nfa = neff(a); nb, nfb = neff(b)
        va, vb = np.nanvar(a, 0, ddof=1), np.nanvar(b, 0, ddof=1)
        d = np.nanmean(b, 0) - np.nanmean(a, 0)
        se2 = va / na + vb / nb
        df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        p = 2 * stats.t.sf(np.abs(d) / np.sqrt(se2), df)
        ok = (nfa >= 0.5 * (PRE[1] - PRE[0] + 1)) & (nfb >= 0.5 * (EV[1] - EV[0] + 1))
    return np.where(ok, d, np.nan), np.where(ok, p, np.nan), np.nanmean(a, 0)


z = np.load(ROOT / "data_trend/summer_holo.npz"); ys_r = z["years"]
sel = (ys_r >= PRE[0]) & (ys_r <= EV[1]); ys_r = ys_r[sel]; rain = z["rain"][sel].astype("f4"); del z
FIELDS = {}
for key, ys, a, pct in (("rain", ys_r, rain, True),) + tuple((v, *local(v), v == "rx1day") for v in
                                                              ("rx1day", "r95ptot", "cdd", "b17on", "b17wd")):
    pre = a[(ys >= PRE[0]) & (ys <= PRE[1])]; evt = a[(ys >= EV[0]) & (ys <= EV[1])]
    d, p, m0 = welch(pre, evt)
    if pct:
        floor = 0.1 if key == "rain" else 1.0
        d = np.where(m0 >= floor, 100 * d / m0, np.nan)
    FIELDS[key] = (np.where(dom, d, np.nan), dom & (p < 0.05))
w = np.cos(np.deg2rad(LAT))[:, None] * np.ones_like(dom, "f8")
for k, (d, s) in FIELDS.items():
    ok = np.isfinite(d)
    print(f"{k}: domain mean {np.nansum(d * w) / w[ok].sum():+.2f}, share significant {w[s & ok].sum() / w[ok].sum():.2f}, "
          f"5-95% {np.nanpercentile(d, 5):+.1f} {np.nanpercentile(d, 95):+.1f}")

PAN = [("rain", "Summer rainfall", "%", 10, "BrBG"), ("rx1day", "Rx1day", "%", 10, "BrBG"),
       ("r95ptot", "R95pTOT", "percentage points", 4, "BrBG"), ("cdd", "CDD", "days", 10, "BrBG_r"),
       ("b17on", "Local onset", "days, later > 0", 10, "PuOr_r"), ("b17wd", "Local withdrawal", "days, later > 0", 10, "PuOr_r")]
EXT = [-125, 170, -45, 54]
LABPOS = {"SAS": (68, 36), "EAS": (104, 46), "WNP": (153, 39), "NAF": (2, 30), "NAM": (-96, 40),
          "SAM": (-62, -38), "SAF": (27, -38), "AUS": (134, -29)}
LABTXT = {r: F.REG_NAME[r] for r in F.REG_ORDER}
if LABTXT["WNP"] == "WN Pacific":
    LABTXT["WNP"] = "WN\nPacific"
lon_e = np.concatenate([LON - 0.9375, [LON[-1] + 0.9375]]); lat_e = np.concatenate([[90], (LAT[:-1] + LAT[1:]) / 2, [-90]])
proj = ccrs.Robinson(central_longitude=20)
W, H = 160, 141
fig = plt.figure(figsize=(W * F.XS * F.MM, H * F.MM))
MW, MX, Y0, GAP = 72.0, (5.0, 83.0), 9.5, 18.5
fig.text(0.5, 1 - 2.0 / H, "8.2 ka event (8.19–8.12 ka) minus pre-event (8.28–8.20 ka)", ha="center", va="top",
         fontweight="bold")
for i, (key, title, unit, lim, cm) in enumerate(PAN):
    ax = fig.add_axes(F.mm_rect(fig, MX[i % 2], 0, MW, 10), projection=proj)
    ax.set_extent(EXT, crs=ccrs.PlateCarree())
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); MH = MW * (y1 - y0) / (x1 - x0)
    yt = Y0 + (i // 2) * (MH + GAP)
    ax.set_position(F.mm_rect(fig, MX[i % 2], yt, MW, MH))
    cmap = plt.get_cmap(cm, 10); norm = BoundaryNorm(np.linspace(-lim, lim, 11), 10)
    d, s = FIELDS[key]
    pm = ax.pcolormesh(lon_e, lat_e, d, cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), rasterized=True)
    yy, xx = np.nonzero(s)
    ax.scatter(LON[xx], LAT[yy], s=0.6, c="k", lw=0, transform=ccrs.PlateCarree())
    ax.coastlines(lw=0.5, color="0.6")
    for r, (la0, la1, lo0, lo1) in REGIONS.items():
        xs = [lo0, lo1, lo1, lo0, lo0] if lo0 < lo1 else [lo0 - 360, lo1, lo1, lo0 - 360, lo0 - 360]
        ax.plot(xs, [la0, la0, la1, la1, la0], color="0.3", lw=0.5, ls=(0, (2, 1.5)), transform=ccrs.PlateCarree())
        if i == 0:
            ax.text(*LABPOS[r], LABTXT[r], color=F.REG_COL[r], fontweight="bold", ha="center", va="center",
                    linespacing=1.0, transform=ccrs.PlateCarree())
    ax.spines["geo"].set_linewidth(0.5); ax.set_title(title, pad=2)
    ax.text(0.0, 1.0, "abcdef"[i], transform=ax.transAxes, fontsize=F.FS_PANEL, fontweight="bold", ha="left", va="bottom")
    cax = fig.add_axes(F.mm_rect(fig, MX[i % 2] + 8, yt + MH + 2.5, MW - 16, 2.4))
    cb = fig.colorbar(pm, cax=cax, orientation="horizontal", ticks=np.linspace(-lim, lim, 5))
    cb.ax.set_xticklabels([f"{v:g}".replace("-", "−") for v in np.linspace(-lim, lim, 5)])
    cb.ax.tick_params(width=0.5, length=2, pad=1.5); cb.outline.set_linewidth(0.5)
    cb.set_label(unit, labelpad=1)
F.save_exact(fig, HERE / "fig_ev82maps")
print("saved")
