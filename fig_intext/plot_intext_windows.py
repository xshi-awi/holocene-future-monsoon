#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from figstyle import MM, REG_COL, REG_ORDER, REG_NAME, split_axes, panel_label
W_ = pd.read_csv(ROOT / "tab_ext/windows.csv")
A = pd.read_csv(ROOT / "tab_coherence/regional_annual_holo.csv"); A = A[(A["mask"] == "primary") & A.year.between(9701, 9800)]
S = pd.read_csv(ROOT / "tab_ext/series.csv")
IDX = [("summer_pr", "Summer rainfall (%)"), ("sdii", "SDII (%)"), ("rx1day", "Rx1day (%)"),
       ("r95ptot", "R95pTOT (pp)"), ("cdd", "CDD (days)")]
PCT = {"summer_pr", "sdii", "rx1day"}


def tab(f):
    return pd.read_csv(f, sep=r"\s+", comment="#", header=None, names=["year", "v"]).set_index("year")["v"]


th = tab(ROOT / "data_unified/forcing_tglob_holo.txt")
dT = tab(ROOT / "data_wind_ssp/tglob_eh2pi_ssp585.txt").loc[2070:2099].mean() - th.loc[9701:9800].mean()
dT245 = tab(ROOT / "data_wind_ssp/tglob_eh2pi_ssp245.txt").loc[2070:2099].mean() - th.loc[9701:9800].mean()

W, H = 160.0, 182.0
fig = plt.figure(figsize=(W * F.XS * MM, H * MM))
XL, XC, CW, RH, GH = 1.0, 27.5, 16.2, 4.2, 5.2
YT = 9.5
ax = fig.add_axes(F.mm_rect(fig, XC, YT, 8 * CW, 3 * (GH + 5 * RH)))
ax.set_xlim(0, 8 * CW); ax.set_ylim(3 * (GH + 5 * RH), 0); ax.set_axis_off()
cmap = plt.get_cmap("BrBG", 8); norm = BoundaryNorm(np.linspace(-2, 2, 9), 8)
PERS = [("holo", "8 ka − 0 ka"), ("ssp585", "SSP5-8.5, 2070–2099 − 0 ka"),
        ("ssp245", "SSP2-4.5, 2070–2099 − 0 ka")]
for i, r in enumerate(REG_ORDER):
    fig.text((XC + (i + 0.5) * CW) / W, 1 - (YT - 1.2) / H, REG_NAME[r], ha="center", va="bottom", color=REG_COL[r])
for b, (per, plab) in enumerate(PERS):
    d = W_[W_.period == per].set_index("region")
    y0 = b * (GH + 5 * RH)
    fig.text(XL / W, 1 - (YT + y0 + GH - 1.0) / H, plab, ha="left", va="bottom", fontweight="bold")
    for j, (k, lab) in enumerate(IDX):
        yc = y0 + GH + (j + 0.5) * RH
        fig.text(XL / W, 1 - (YT + yc) / H, lab, ha="left", va="center")
        for i, r in enumerate(REG_ORDER):
            v = d.loc[r, k]; p = d.loc[r, f"{k}_p"]
            yr = A[A.region == r][k]
            sd = (100 * yr.std() / yr.mean()) if k in PCT else yr.std()
            zz = np.clip(v / sd, -2, 2) * (-1 if k == "cdd" else 1)
            ax.add_patch(plt.Rectangle((i * CW + 0.15, yc - RH / 2 + 0.15), CW - 0.3, RH - 0.3, color=cmap(norm(zz)), lw=0))
            ax.text((i + 0.5) * CW, yc, (f"{v:.0f}" if abs(v) >= 9.5 else f"{v:.1f}").replace("-", "\u2212"), ha="center", va="center",
                    fontweight="bold" if p < 0.05 else "normal", color="w" if abs(zz) > 1.4 else "k")
ya = YT + 3 * (GH + 5 * RH)
cax = fig.add_axes(F.mm_rect(fig, XC + 1.5 * CW, ya + 2.5, 5 * CW, 2.4))
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                  ticks=[-2, -1, 0, 1, 2])
cb.set_label("Change / interannual s.d. at 0 ka (wetter or more intense to the right; CDD sign reversed)", labelpad=2)
cb.ax.tick_params(width=0.5, length=2.0); cb.outline.set_linewidth(0.5)
fig.text(XL / W, 1 - 1.0 / H, "a", fontsize=F.FS_PANEL, fontweight="bold", ha="left", va="top")
fig.text((XL + 4.0) / W, 1 - 1.0 / H, "Bold numbers: p < 0.05", ha="left", va="top")

Y2, H2 = ya + 22.0, 40.0
bx = fig.add_axes(F.mm_rect(fig, 13.0, Y2, 38.0, H2))
for per, filled, mk in (("holo", False, "o"), ("ssp245", True, "^"), ("ssp585", True, "o")):
    d = W_[W_.period == per].set_index("region")
    for r in REG_ORDER:
        bx.plot(d.loc[r, "summer_pr"], d.loc[r, "rx1day"], mk, ms=4.0 if mk == "o" else 3.6, mew=0.7,
                mec=REG_COL[r], mfc=REG_COL[r] if filled else "w", zorder=3)
d = W_[W_.period == "ssp585"].set_index("region")
bx.annotate(REG_NAME["NAF"], (d.loc["NAF", "summer_pr"], d.loc["NAF", "rx1day"]), xytext=(-4, 0),
            textcoords="offset points", color=REG_COL["NAF"], ha="right", va="center")
bx.text(-25, 9, REG_NAME["NAM"], color=REG_COL["NAM"], ha="left", va="bottom")
lo, hi = -26, 40
bx.plot([lo, hi], [lo, hi], color="0.5", lw=0.6, ls=(0, (3, 2)), zorder=1)
bx.axhspan(6 * dT, 7 * dT, color="0.85", lw=0, zorder=0)
bx.axhspan(6 * dT245, 7 * dT245, color="0.92", lw=0, zorder=0)
bx.text(lo + 1, 7 * dT + 0.8, f"CC \u00d7 {dT:.1f} K", color="0.3", va="bottom", ha="left")
bx.text(hi - 1, 6 * dT245 - 0.8, f"CC \u00d7 {dT245:.1f} K", color="0.45", va="top", ha="right")
bx.text(30, 37, "1:1", ha="center", va="center", color="0.4")
bx.set_xlim(lo, hi); bx.set_ylim(lo, hi); bx.set_xticks([-20, 0, 20, 40]); bx.set_yticks([-20, 0, 20, 40])
bx.axhline(0, color="0.75", lw=0.5, zorder=0); bx.axvline(0, color="0.75", lw=0.5, zorder=0)
bx.set_xlabel("Summer rainfall change (%)", labelpad=1); bx.set_ylabel("Rx1day change (%)", labelpad=1)
panel_label(bx, "b", x=-0.24, y=1.02)
hb = [Line2D([], [], ls="", marker="o", mfc="w", mec="k", ms=4, mew=0.7, label="8 ka − 0 ka"),
      Line2D([], [], ls="", marker="o", mfc="k", mec="k", ms=4, label="SSP5-8.5 − 0 ka"),
      Line2D([], [], ls="", marker="^", mfc="k", mec="k", ms=3.6, label="SSP2-4.5 − 0 ka")]
fig.legend(handles=hb, loc="upper left", bbox_to_anchor=(13.0 / W, 1 - (Y2 + H2 + 9.5) / H), ncol=1,
           handletextpad=0.2, borderaxespad=0, labelspacing=0.2)
for k, (var, ylab, lab, x0, w) in enumerate((("summer_pr", "Summer rainfall (%)", "c", 66.0, 40.0),
                                             ("r95ptot", "R95pTOT (pp)", "d", 120.0, 35.5))):
    h, f = split_axes(fig, F.mm_cell(fig, x0, Y2, w, H2))
    for hemi, regs, c in (("NH", REG_ORDER[:5], "#9E1B32"), ("SH", REG_ORDER[5:], "#2C7FB8")):
        g = S[S.region.isin(regs)]
        hh = g[g.src == "holo"].groupby("ka")[var].mean()
        h.plot(hh.index, hh.values, color=c, lw=1.0, label=f"{hemi} regions")
        for s, ls in (("ssp585", "-"), ("ssp245", (0, (3, 1.5)))):
            ff = g[g.src == s].groupby("year")[var].mean()
            f.plot(ff.index, ff.values, color=c, lw=1.0, ls=ls)
    for a in (h, f):
        a.axhline(0, color="0.7", lw=0.5)
    h.set_ylabel(ylab, labelpad=1); h.set_xticks([8, 4, 0]); f.set_xticks([2000, 2100])
    h.set_xlabel("ka BP", labelpad=1); f.set_xlabel("Year CE", labelpad=1)
    panel_label(h, lab, x=-0.25, y=1.02)
hc = [Line2D([], [], color="#9E1B32", lw=1.0, label="NH regions"), Line2D([], [], color="#2C7FB8", lw=1.0, label="SH regions"),
      Line2D([], [], color="k", lw=1.0, label="SSP5-8.5"), Line2D([], [], color="k", lw=1.0, ls=(0, (3, 1.5)), label="SSP2-4.5")]
fig.legend(handles=hc, loc="upper left", bbox_to_anchor=(66.0 / W, 1 - (Y2 + H2 + 9.5) / H), ncol=4,
           handlelength=1.8, columnspacing=1.0, borderaxespad=0)
F.save_exact(fig, HERE / "fig_intext_windows")
print("saved dT", round(dT, 2), round(dT245, 2))
