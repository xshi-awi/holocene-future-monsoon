#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from figstyle import MM, REG_COL, REG_ORDER, REG_NAME, GREY, panel_label
SH = {"SAM", "SAF", "AUS"}
W, H = 160.0, 206.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))
R = lambda x, y, w, h: F.mm_rect(fig, x, y, w, h)
MON3 = ["Jan", "Apr", "Jul", "Oct"]

I = pd.read_csv(ROOT / "tab_mech/insolation.csv").pivot(index="lat", columns="month", values="d_srad0d").sort_index()
lat, mon, z = I.index.values, I.columns.values, I.values
lev = np.arange(-35, 36, 5)
cmap = plt.get_cmap("RdBu_r", len(lev) - 1); norm = BoundaryNorm(lev, cmap.N)
Y1, H1 = 6.0, 40.0
ax = fig.add_axes(R(12.0, Y1, 40.0, H1))
cf = ax.contourf(mon, lat, z, levels=lev, cmap=cmap, norm=norm)
ax.contour(mon, lat, z, levels=[l for l in lev if l != 0], colors="k", linewidths=0.5)
ax.contour(mon, lat, z, levels=[0], colors="k", linewidths=1.0)
ax.set_xticks(mon); ax.set_xticklabels(list("JFMAMJJASOND"))
yt = np.arange(-30, 31, 15)
ax.set_yticks(yt); ax.set_yticklabels([f"{abs(v)}°{'S' if v < 0 else ('N' if v > 0 else '')}" for v in yt])
ax.set_xlim(1, 12); ax.set_ylim(lat.min(), lat.max())
ax.set_xlabel("Model calendar month", labelpad=1)
ax.set_title("Insolation, 8 ka − 0 ka")
for s in ("top", "right"):
    ax.spines[s].set_visible(True)
cax = fig.add_axes(R(53.5, Y1, 2.4, H1))
cb = fig.colorbar(cf, cax=cax, ticks=lev[1::2]); cb.ax.tick_params(width=0.5, length=2.0)
cb.outline.set_linewidth(0.5)
cb.ax.set_title("W m$^{-2}$", pad=3)
panel_label(ax, "a", x=-0.2, y=1.02)

P = pd.read_csv(ROOT / "tab_mech/phase.csv").set_index(["window", "region"])
wrap = lambda d: (d + 182.5) % 365 - 182.5
VARS = [("pr", "Rainfall", "k", "o"), ("ttc", "Temperature contrast (TTC)", "#C0392B", "s"),
        ("u850", "U850", "#2C7FB8", "^")]
AMP_MIN, XLO, XHI = 0.5, -22, 38
yr = np.arange(len(REG_ORDER))
axb = None
for k, (per, title) in enumerate((("ka80", "8 ka − 0 ka"), ("fut585", "SSP5-8.5 − 0 ka"))):
    a = fig.add_axes(R(86.0 + k * 37.5, Y1, 33.5, H1), sharey=axb); axb = axb or a
    for j, (v, lab, c, m) in enumerate(VARS):
        for i, r in enumerate(REG_ORDER):
            d = wrap(P.loc[(per, r), f"{v}_phase"] - P.loc[("ka0", r), f"{v}_phase"])
            amp = min(P.loc[(per, r), f"{v}_amp"], P.loc[("ka0", r), f"{v}_amp"])
            yi = i + (j - 1) * 0.27; xp = float(np.clip(d, XLO + 1.5, XHI - 1.5))
            a.plot(xp, yi, ls="", marker=m, ms=3.4, mec=c, mfc=c if amp >= AMP_MIN else "white", mew=0.7, zorder=3)
            if xp != d:
                a.annotate(f"{d:+.0f} d", (xp, yi), xytext=(-4, 0), textcoords="offset points",
                           ha="right", va="center", color=c)
    a.axvline(0, color=GREY, lw=0.5); a.axhline(4.5, color="0.6", lw=0.5, ls="--")
    for yi in yr[:-1] + 0.5:
        a.axhline(yi, color="0.9", lw=0.5, zorder=0)
    a.set_xlim(XLO, XHI); a.set_xticks([-20, 0, 20])
    a.set_ylim(len(REG_ORDER) - 0.5, -0.5)
    a.set_title(title); a.set_xlabel("Phase change (days)", labelpad=1)
    a.tick_params(axis="y", length=0)
    if k == 0:
        a.set_yticks(yr); a.set_yticklabels([REG_NAME[r] for r in REG_ORDER])
        for tl, r in zip(a.get_yticklabels(), REG_ORDER):
            tl.set_color(REG_COL[r])
    else:
        a.tick_params(labelleft=False)
    panel_label(a, "bc"[k], x=-0.04 if k else -0.52, y=1.02)
Hd = [Line2D([], [], ls="", marker=m, ms=3.4, mec=c, mfc=c, label=lab) for v, lab, c, m in VARS]
Hd += [Line2D([], [], ls="", marker="o", ms=3.4, mec="0.4", mfc="white", label="weak seasonal cycle")]
fig.legend(handles=Hd, loc="upper left", bbox_to_anchor=(60.0 / W, 1 - (Y1 + H1 + 9.0) / H), ncol=2,
           handletextpad=0.2, columnspacing=1.0, borderaxespad=0, labelspacing=0.25)

C = pd.read_csv(ROOT / "tab_mech/itcz.csv").pivot_table(index=["sector", "month"], columns="window", values="centroid")
WIN = [("ka0", "0 ka", "k"), ("ka80", "8 ka", "#E66101"), ("fut585", "SSP5-8.5 2070–2099", "#5E3C99")]
SECT = [("Africa", "20°W–40°E"), ("Asia", "60–150°E"), ("Australasia", "100–160°E"), ("America", "110–40°W")]
Y2, HT, HB = 79.0, 27.0, 13.0
m12 = np.arange(1, 13)
for s_i, (sec, lon) in enumerate(SECT):
    x0 = 14.0 + s_i * 37.5
    a = fig.add_axes(R(x0, Y2, 30.5, HT)); b = fig.add_axes(R(x0, Y2 + HT + 2.0, 30.5, HB), sharex=a)
    for key, lab, c in WIN:
        a.plot(m12, C.loc[sec][key].values, color=c, lw=1.0, marker="o", ms=1.8, label=lab)
        if key != "ka0":
            b.plot(m12, C.loc[sec][key].values - C.loc[sec]["ka0"].values, color=c, lw=1.0, marker="o", ms=1.8)
    a.axhline(0, color=GREY, lw=0.5, ls=":"); b.axhline(0, color=GREY, lw=0.5)
    a.set_title(f"{sec} ({lon})"); a.set_ylim(-14, 12); b.set_ylim(-3, 4)
    a.set_yticks([-10, 0, 10]); b.set_yticks([-2, 0, 2])
    a.tick_params(labelbottom=False); b.set_xticks([1, 4, 7, 10]); b.set_xticklabels(MON3)
    b.set_xticks(m12, minor=True); b.tick_params(axis="x", which="minor", length=1.2, width=0.5)
    b.set_xlim(0.6, 12.4)
    if s_i == 0:
        a.set_ylabel("Rain centroid (°N)"); b.set_ylabel("Δ (°)")
    panel_label(a, "defg"[s_i], x=-0.06, y=1.03)
Hc = [Line2D([], [], color=c, lw=1.0, marker="o", ms=1.8, label=lab) for key, lab, c in WIN]
fig.legend(handles=Hc, loc="lower right", bbox_to_anchor=(1 - 2.0 / W, 1 - (Y2 - 6.0) / H), ncol=3,
           handlelength=1.6, columnspacing=1.2, borderaxespad=0)
fig.text(14.0 / W, 1 - (Y2 - 6.0) / H, "Rainfall centroid latitude, 30°S–30°N", ha="left", va="bottom")

B = pd.read_csv(ROOT / "tab_mech/monthly_budget.csv").set_index(["period", "region", "month"])
TERMS = [("dP", "Rainfall change", "k", 1.2), ("dTH", "Thermodynamic", "#d95f02", 1.0),
         ("dDY", "Dynamic", "#1b9e77", 1.0)]
Y3, HH, PW3, PG3 = 146.0, 24.0, 16.6, 1.6
first = None
for row, (per, rlab) in enumerate((("holo", "8 ka − 0 ka"), ("fut585", "SSP5-8.5 − 0 ka"))):
    for col, r in enumerate(REG_ORDER):
        a = fig.add_axes(R(16.0 + col * (PW3 + PG3), Y3 + row * (HH + 3.0), PW3, HH), sharey=first)
        first = first or a
        order = (list(range(7, 13)) + list(range(1, 7))) if r in SH else list(range(1, 13))
        season = [11, 12, 1, 2, 3] if r in SH else [5, 6, 7, 8, 9]
        xs = np.arange(12)
        for i, mth in enumerate(order):
            if mth in season:
                a.axvspan(i - 0.5, i + 0.5, color="0.9", lw=0, zorder=0)
        for t, lab, c, lw in TERMS:
            a.plot(xs, [B.loc[(per, r, mth), t] for mth in order], color=c, lw=lw, zorder=3)
        a.axhline(0, color=GREY, lw=0.5)
        a.set_xlim(-0.5, 11.5); a.set_ylim(-3, 2.5); a.set_yticks([-2, 0, 2])
        a.set_xticks(xs, minor=True); a.set_xticks([0, 6])
        a.tick_params(axis="x", which="minor", length=1.2, width=0.5)
        a.set_xticklabels(["Jul", "Jan"] if r in SH else ["Jan", "Jul"])
        if row == 0:
            a.set_title(REG_NAME[r], color=REG_COL[r], fontweight="bold", pad=2)
            a.tick_params(labelbottom=False)
        if col == 0:
            a.set_ylabel(f"{rlab}\n(mm day$^{{-1}}$)")
        else:
            a.tick_params(labelleft=False)
Hb = [Line2D([], [], color=c, lw=lw, label=lab) for t, lab, c, lw in TERMS]
Hb += [Patch(color="0.9", lw=0, label="local summer")]
fig.legend(handles=Hb, loc="lower right", bbox_to_anchor=(1 - 2.0 / W, 1 - (Y3 - 6.5) / H), ncol=4,
           handlelength=1.6, columnspacing=1.0, borderaxespad=0)
fig.text(16.0 / W, 1 - (Y3 - 6.5) / H, "Monthly moisture budget", ha="left", va="bottom")
fig.text(13.0 / W, 1 - (Y3 - 6.5) / H, "h", fontsize=F.FS_PANEL, fontweight="bold", ha="right", va="bottom")
F.save_exact(fig, HERE / "fig_s4_mechanism")
print("saved")
