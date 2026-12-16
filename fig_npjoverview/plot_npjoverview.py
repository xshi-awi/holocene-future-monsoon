#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from figstyle import MM, REG_COL, REG_ORDER, REG_NAME, split_axes, panel_label, ka, mm_rect, mm_cell
from unified import LAT, LON, REGIONS, FRAME_OFF

DU = ROOT / "data_unified"
mk = np.load(DU / "ref/masks.npz"); rf = np.load(DU / "ref/ref_fields.npz")
wd80 = np.load(ROOT / "fig_framework/wd_ka80.npz")["wd_ka80"]
dom = mk["primary"]
z = np.load(DU / "out_holo/local_9700.npz"); ys = z["years"]
on = z["b17on"][(ys >= 9701) & (ys <= 9798)].astype("f4"); on[on == -999] = np.nan
on0 = np.nanmean(on, 0)
cal = (on0 + FRAME_OFF) % 365
month = np.digitize(cal, np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[1:-1])
month = np.where(dom & np.isfinite(on0), month, np.nan)
RD = pd.read_csv(ROOT / "data_regdef/regdef_annual_holo.csv"); RD = RD[RD.region == "NAF"]
LAT_ITCZ = {"ka80": RD[RD.year.between(1750, 1850)].itcz_lat.mean(), "ka0": RD[RD.year.between(9701, 9800)].itcz_lat.mean()}
MR = np.load(ROOT / "data_regdef/masks_regdef.npz")
S = pd.read_csv(ROOT / "tab_ens/series.csv")


def tab(f):
    return pd.read_csv(f, sep=r"\s+", comment="#", header=None, names=["year", "v"]).set_index("year")["v"]


ins_n, ins_s = tab(DU / "forcing_insNH_JJA.txt"), tab(DU / "forcing_insSH_DJF.txt")
th = tab(DU / "forcing_tglob_holo.txt"); t0 = th.loc[9701:9800].mean()
tf = {s: pd.concat([tab(ROOT / "data_wind_ssp/tglob_eh2pi_hist.txt"), tab(ROOT / f"data_wind_ssp/tglob_eh2pi_{s}.txt")])
      for s in ("ssp245", "ssp585")}

ONSET_T = "onsetT" in sys.argv[1:]
FM = DU / "forcing_monthly"


def seas_series(var, exp, months):
    m = pd.read_csv(FM / f"{var}_{exp}.txt", sep=r"\s+", comment="#", names=["year", "month", "v"])
    g = m[m.month.isin(months)].groupby("year").v
    return g.mean()[g.count() == len(months)]


tn = seas_series("t2m_nhland", "holo", [6, 7, 8]); tn0 = tn.loc[9701:9800].mean()
tnj = {"holo": tn - tn0}
for sc in ("ssp245", "ssp585"):
    tnj[sc] = pd.concat([seas_series("t2m_nhland", "hist", [6, 7, 8]), seas_series("t2m_nhland", sc, [6, 7, 8])]) - tn0
if ONSET_T:
    SEAS = {"n": ([5, 6], "May–Jun", "N Hem. land"), "s": ([10, 11], "Oct–Nov", "S Hem. land")}
    ins_n, ins_s = (seas_series(f"ins_{k}1030", "holo", SEAS[k][0]) for k in ("n", "s"))
    tl = {}
    for k, var in (("n", "t2m_nhland"), ("s", "t2m_shland")):
        h_ = seas_series(var, "holo", SEAS[k][0]); r0 = h_.loc[9701:9800].mean()
        tl[k] = {"holo": h_ - r0}
        for sc in ("ssp245", "ssp585"):
            tl[k][sc] = pd.concat([seas_series(var, "hist", SEAS[k][0]), seas_series(var, sc, SEAS[k][0])]) - r0

W, H = 160.0, 214.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))

XM, WMAP = 4.0, 133.0
HMAP = WMAP / 2.781
ax = fig.add_axes(mm_rect(fig, XM, 5.0, WMAP, HMAP), projection=ccrs.Robinson(central_longitude=20))
ax.set_extent([-125, 170, -42, 52], crs=ccrs.PlateCarree())
cols = plt.get_cmap("twilight_shifted", 12)
lon_e = np.concatenate([LON - 0.9375, [LON[-1] + 0.9375]]); lat_e = np.concatenate([[90], (LAT[:-1] + LAT[1:]) / 2, [-90]])
pm = ax.pcolormesh(lon_e, lat_e, month, cmap=cols, norm=BoundaryNorm(np.arange(-0.5, 12.5), 12),
                   transform=ccrs.PlateCarree(), rasterized=True)
LS_EDGE = {"ka80": (0, (2.5, 1.5)), "fut585": "-"}
for m_, key in ((wd80, "ka80"), (rf["wd_fut585"], "fut585")):
    m, lo = add_cyclic_point(m_.astype(float), coord=LON)
    ax.contour(lo, LAT, m, levels=[0.5], colors="0.15", linewidths=1.0, linestyles=[LS_EDGE[key]], transform=ccrs.PlateCarree())
ax.coastlines(lw=1.0, color="0.6")
for r, (la0, la1, lo0, lo1) in REGIONS.items():
    xs = [lo0, lo1, lo1, lo0, lo0] if lo0 < lo1 else [lo0 - 360, lo1, lo1, lo0 - 360, lo0 - 360]
    ax.plot(xs, [la0, la0, la1, la1, la0], color="0.45", lw=1.0, ls=(0, (2, 1.5)), transform=ccrs.PlateCarree())
LABPOS = {"SAS": (62, 37), "EAS": (93, 46), "WNP": (169, 34), "NAF": (-30, 40), "NAM": (-112, 38),
          "SAM": (-101, -22), "SAF": (35, -38), "AUS": (154, -34)}
LABTXT = {"WNP": "WN\nPacific"} if REG_NAME["WNP"] == "WN Pacific" else {}
for r in REGIONS:
    key = "naf_cells" if r == "NAF" else r
    m, lo_ = add_cyclic_point(MR[key].astype(float), coord=LON)
    ax.contour(lo_, LAT, m, levels=[0.5], colors=[REG_COL[r]], linewidths=1.2, transform=ccrs.PlateCarree())
    ax.text(*LABPOS[r], LABTXT.get(r, REG_NAME[r]), color=REG_COL[r], fontweight="bold",
            ha="right" if r == "WNP" else "center", va="center", linespacing=1.0, transform=ccrs.PlateCarree())
for key, ls in (("ka80", (0, (2, 1))), ("ka0", "-")):
    ax.plot([-15, 20], [LAT_ITCZ[key]] * 2, color=REG_COL["NAF"], lw=1.2, ls=ls, transform=ccrs.PlateCarree())
ax.spines["geo"].set_linewidth(1.0)
ax.text(0.0, 1.01, "a", transform=ax.transAxes, fontsize=F.FS_PANEL, fontweight="bold", ha="left", va="bottom")
cax = fig.add_axes(mm_rect(fig, XM + WMAP + 3.0, 9.0, 2.6, HMAP - 8.0))
cb = fig.colorbar(pm, cax=cax, ticks=range(12))
cb.ax.set_yticklabels(list("JFMAMJJASOND")); cb.set_label("Onset month, 0 ka")
cb.ax.tick_params(length=2.0)
hd = [Line2D([], [], color="0.15", lw=1.0, ls=LS_EDGE["ka80"], label="Domain edge, 8 ka"),
      Line2D([], [], color="0.15", lw=1.0, ls="-", label="Domain edge, SSP5-8.5 2070–2099"),
      Line2D([], [], color=REG_COL["NAF"], lw=1.2, ls=(0, (2, 1)), label="N Africa rain-belt latitude, 8 ka"),
      Line2D([], [], color=REG_COL["NAF"], lw=1.2, ls="-", label="N Africa rain-belt latitude, 0 ka"),
      Line2D([], [], color="0.45", lw=1.0, ls=(0, (2, 1.5)), label="Sector box (rainfall and extremes)"),
      Line2D([], [], color="0.3", lw=1.2, label="Domain of the region-specific definition")]
yleg = 5.0 + HMAP + 1.5
fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(XM / W, 1 - yleg / H), ncol=2,
           borderaxespad=0, handlelength=2.4, columnspacing=1.5, labelspacing=0.25)

X0, X1 = 17.0, 156.0
yB = yleg + 19.0
WSP = 0.06 if ONSET_T else 0.15
bh, bf = split_axes(fig, mm_cell(fig, X0, yB, X1 - X0, 12.5), wspace=WSP)
INS_LAB = ((f"{SEAS['n'][1]} 10–30°N", f"{SEAS['s'][1]} 10–30°S") if ONSET_T else ("JJA 10–30°N", "DJF 10–30°S"))
for s, c, lab in ((ins_n, REG_COL["SAS"], INS_LAB[0]), (ins_s, REG_COL["AUS"], INS_LAB[1])):
    a = (s - s.loc[9701:9800].mean()).loc[1505:]
    bh.plot(ka(a.index.values), a.values, color=c, lw=1.0, label=lab)
bh.axhline(0, color="0.6", lw=1.0); bh.set_ylabel("Insolation\n(W m$^{-2}$)")
hb, lb = bh.get_legend_handles_labels()
bh.legend(hb + [Patch(fc="0.88", ec="none")], lb + ["8.2 ka event"], loc="lower left", ncol=3,
          handlelength=1.6, columnspacing=1.5, bbox_to_anchor=(0.0, 1.0), borderaxespad=0.1)
bf.text(0.5, 0.5, "orbit ≈ 1950", transform=bf.transAxes, ha="center", va="center", color="0.4")
bh.tick_params(labelbottom=False); bf.tick_params(labelbottom=False)
panel_label(bh, "b", x=-0.115, y=1.05)
ch, cf = split_axes(fig, mm_cell(fig, X0, yB + 15.0, X1 - X0, 12.5), wspace=WSP, sharey=ONSET_T)
SSPLAB = {"ssp245": "SSP2-4.5", "ssp585": "SSP5-8.5"}
if ONSET_T:
    for k, c in (("n", REG_COL["SAS"]), ("s", REG_COL["AUS"])):
        a = tl[k]["holo"].rolling(101, center=True, min_periods=50).mean()
        ch.plot(ka(a.index.values), a.values, color=c, lw=1.0, label=f"{SEAS[k][2]}, {SEAS[k][1]}")
        for s, ls in (("ssp245", (0, (3, 1.5))), ("ssp585", "-")):
            x = tl[k][s].loc[1951:2099].rolling(11, center=True, min_periods=6).mean()
            cf.plot(x.index.values, x.values, color=c, lw=1.0, ls=ls)
    ch.legend(loc="upper left", ncol=2, handlelength=1.6, columnspacing=1.5, borderaxespad=0.1)
    cf.legend([Line2D([], [], color="k", lw=1.0, ls=(0, (3, 1.5))), Line2D([], [], color="k", lw=1.0)],
              [SSPLAB["ssp245"], SSPLAB["ssp585"]], loc="upper left", handlelength=2.0, borderaxespad=0.1)
    ch.set_ylim(-1.6, 6.8); ch.set_yticks([0, 3, 6]); ch.set_ylabel("Land T\n(K)")
else:
    a = tnj["holo"].rolling(101, center=True, min_periods=50).mean()
    ch.plot(ka(a.index.values), a.values, color="k", lw=1.0)
    for s, ls in (("ssp245", (0, (3, 1.5))), ("ssp585", "-")):
        x = tnj[s].loc[1951:2099].rolling(11, center=True, min_periods=6).mean()
        cf.plot(x.index.values, x.values, color="k", lw=1.0, ls=ls, label=SSPLAB[s])
    cf.legend(loc="upper left", handlelength=2.0, borderaxespad=0.1)
    ch.set_ylim(-0.45, 0.95); ch.set_yticks([0, 0.5]); ch.set_ylabel("NH land\nJJA T (K)")
    cf.set_ylim(-0.9, 7.0); cf.set_yticks([0, 3, 6]); cf.set_ylabel("K", labelpad=1)
for axx in (ch, cf):
    axx.axhline(0, color="0.6", lw=1.0)
bf.set_xticks([2000, 2050, 2100]); cf.set_xticks([2000, 2050, 2100])
ch.set_xlabel("ka BP", labelpad=1); cf.set_xlabel("Year CE", labelpad=1)

OFF = 22.0
yC = yB + 15.0 + 12.5 + 13.0
PW = (X1 - X0 - 5.0) / 2
for k, (var, title, lab) in enumerate((("on_dVE", "Onset (ensemble median and IQR)", "c"),
                                       ("wd_dVE", "Withdrawal (ensemble median and IQR)", "d"))):
    h, f = split_axes(fig, mm_cell(fig, X0 + k * (PW + 5.0), yC, PW, H - yC - 9.0))
    for i, r in enumerate(REG_ORDER):
        o = -i * OFF - (6 if i >= 5 else 0)
        c = REG_COL[r]
        g = S[(S.region == r) & (S["var"] == var) & (S.src == "holo")].sort_values("x")
        h.fill_between(g.x, g.q25 + o, g.q75 + o, color=c, alpha=0.25, lw=0)
        h.plot(g.x, g["median"] + o, color=c, lw=1.0)
        h.axhline(o, color="0.8", lw=1.0, zorder=0)
        for s, ls in (("fut_ssp585", "-"), ("fut_ssp245", (0, (3, 1.5)))):
            gg = S[(S.region == r) & (S["var"] == var) & (S.src == s)].sort_values("x")
            if s == "fut_ssp585":
                f.fill_between(gg.x, gg.q25 + o, gg.q75 + o, color=c, alpha=0.25, lw=0)
            f.plot(gg.x, gg["median"] + o, color=c, lw=1.0, ls=ls)
        f.axhline(o, color="0.8", lw=1.0, zorder=0)
        if k == 0:
            h.text(-0.015, o, REG_NAME[r], color=c, fontweight="bold", ha="right", va="center", clip_on=False,
                   transform=h.get_yaxis_transform())
    h.axhline(-4.5 * OFF - 3, color="0.5", lw=1.0, ls="--")
    h.set_yticks([]); h.spines["left"].set_visible(False)
    h.set_ylim(-7 * OFF - 6 - 18, 30)
    h.plot([8.25, 8.25], [16, 26], color="k", lw=1.0)
    h.text(8.15, 21, "10 d, later ↑", va="center", ha="left")
    h.set_xlabel("ka BP", labelpad=1); f.set_xlabel("Year CE", labelpad=1)
    h.set_title(title, loc="left", pad=3)
    panel_label(h, lab, x=-0.03 if k else -0.30, y=1.0)
F.save_exact(fig, HERE / ("fig_npjoverview_onsetT" if ONSET_T else "fig_npjoverview"))
print("saved")
