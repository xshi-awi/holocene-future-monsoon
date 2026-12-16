#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
from matplotlib.lines import Line2D
scn = sys.argv[1] if len(sys.argv) > 1 else "ssp585"
fut = "fut585" if scn == "ssp585" else "fut245"
M = pd.read_csv(ROOT / "tab_ens/members.csv"); S = pd.read_csv(ROOT / "tab_ens/summary.csv")
MALL = M.copy()
M = M[M.vote & (M.family == "P")]; S = S[S.set == "P"]
S245 = S[S.period == "fut245"]
SYM = {"consensus": dict(marker="D", mfc="k"), "majority": dict(marker="D", mfc="w"),
       "lean": dict(marker="o", mfc="w"), "divergent": dict(marker="x", mfc="k")}
cols = [("holo", "on_dVE", "Onset"), ("holo", "wd_dVE", "Withdrawal"), (fut, "on_dVE", "Onset"), (fut, "wd_dVE", "Withdrawal")]
W, H = 160, 134
fig = plt.figure(figsize=(W * F.XS * F.MM, H * F.MM))
X0, X1, PG = 17.5, 155.0, 6.0
PWd = (X1 - X0 - 3 * PG) / 4
YD, HD = 11.0, 52.0
axs = []
for k in range(4):
    axs.append(fig.add_axes(F.mm_rect(fig, X0 + k * (PWd + PG), YD, PWd, HD), sharey=axs[0] if k else None))
for a in axs[1:]:
    a.tick_params(labelleft=False)
for k, (ax, (per, var, title)) in enumerate(zip(axs, cols)):
    for i, r in enumerate(F.REG_ORDER):
        y = i
        g = M[(M.region == r) & (M.period == per) & (M["var"] == var)].dropna(subset=["delta"])
        jit = np.linspace(-0.22, 0.22, max(len(g), 1))
        sig = g.p.values < 0.05
        ax.scatter(g.delta.values, y + jit[:len(g)], s=9, c=np.where(sig, F.REG_COL[r], "white"),
                   edgecolors=F.REG_COL[r], linewidths=0.6, zorder=3)
        s = S[(S.region == r) & (S.period == per) & (S["var"] == var)]
        if len(s):
            s = s.iloc[0]
            ax.plot([s["median"]] * 2, [y - 0.32, y + 0.32], color="k", lw=1.4, zorder=4)
            if s.verdict in SYM:
                ax.plot([1.09], [y], ls="", ms=3.8, mec="k", mew=0.7, transform=ax.get_yaxis_transform(),
                        clip_on=False, **SYM[s.verdict])
        rd = g[g.defn == "exist_regdef"]
        if len(rd):
            ax.scatter(rd.delta, [y], marker="*", s=34, c="k", zorder=5, linewidths=0)
        if per.startswith("fut") and scn == "ssp585":
            s2 = S245[(S245.region == r) & (S245["var"] == var)]
            if len(s2):
                ax.scatter(s2["median"], [y + 0.36], marker="v", s=16, facecolors="white", edgecolors="k",
                           linewidths=0.7, zorder=6)
        if r == "NAF":
            g0 = MALL[(MALL.region == r) & (MALL.defn == "exist_regdef_lat0ka_sens") & (MALL.period == per)
                      & (MALL["var"] == var)]
            if len(g0):
                ax.scatter(g0.delta, [y - 0.36], marker="*", s=34, facecolors="white", edgecolors="k",
                           linewidths=0.6, zorder=6)
    ax.axvline(0, color=F.GREY, lw=0.5, zorder=1)
    ax.axhline(4.5, color=F.GREY, lw=0.5, ls="--")
    ax.set_title(title)
    ax.set_xlim(-32, 35); ax.set_xticks([-20, 0, 20]); ax.set_xticks([-10, 10], minor=True)
    ax.set_xticklabels(["−20", "0", "20"])
    ax.set_xlabel("Change (days)")
    F.panel_label(ax, "abcd"[k], x=-0.03, y=1.02)
fut_head = "2070–2099 − 0 ka, " + ("SSP5-8.5" if scn == "ssp585" else "SSP2-4.5")
for (i, j), lab in (((0, 1), "8 ka − 0 ka"), ((2, 3), fut_head)):
    p0, p1 = axs[i].get_position(), axs[j].get_position()
    yh = 1 - 4.0 / H
    fig.text((p0.x0 + p1.x1) / 2, yh, lab, ha="center", va="bottom", fontweight="bold")
    fig.add_artist(Line2D([p0.x0 + 0.005, p1.x1 - 0.005], [yh - 0.004] * 2, color="0.3", lw=0.6))
axs[0].set_yticks(range(8)); axs[0].set_yticklabels([F.REG_NAME[r] for r in F.REG_ORDER])
axs[0].tick_params(axis="y", length=0)
axs[0].invert_yaxis()
H1 = [Line2D([], [], ls="", marker="o", ms=3.5, mfc="0.3", mec="0.3", label="member, p < 0.05"),
      Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec="0.3", label="member, not significant"),
      Line2D([], [], ls="", marker="|", ms=7, mec="k", mew=1.4, label="median"),
      Line2D([], [], ls="", marker="*", ms=6, mfc="k", mec="k", label="region-specific definition"),
      Line2D([], [], ls="", marker="*", ms=6, mfc="w", mec="k", label=F.REG_NAME["NAF"] + " at the fixed 0 ka latitude")]
if scn == "ssp585":
    H1.append(Line2D([], [], ls="", marker="v", ms=4, mfc="w", mec="k", label="SSP2-4.5 median"))
yl = 1 - (YD + HD + 9.5) / H
fig.legend(handles=H1, loc="upper left", bbox_to_anchor=(0.5 / W, yl), ncol=2, handletextpad=0.3,
           columnspacing=1.2, borderaxespad=0, labelspacing=0.35)
HV = [Line2D([], [], ls="", ms=3.8, mec="k", mew=0.7, label=k, **v) for k, v in SYM.items()]
fig.legend(handles=HV, loc="upper right", bbox_to_anchor=(1 - 0.5 / W, yl), ncol=2, handletextpad=0.3,
           columnspacing=1.0, title="verdict (right of each panel)", borderaxespad=0, labelspacing=0.35)
L = pd.read_csv(ROOT / "tab_ens/lam_holo.csv"); L = L[L.period == "holo"].groupby("region").median(numeric_only=True)
YE, HE = H - 11.5 - 30.0, 30.0
ae = fig.add_axes(F.mm_rect(fig, X0, YE, X1 - X0, HE))
xs = np.arange(len(F.REG_ORDER))
for j, (k, lab) in enumerate((("on", "onset"), ("wd", "withdrawal"))):
    x0 = xs + (j - 0.5) * 0.42
    tot = L.loc[F.REG_ORDER, f"{k}_ddVE"].values; sun = L.loc[F.REG_ORDER, f"{k}_dlam_days"].values
    cal = L.loc[F.REG_ORDER, f"{k}_calendar"].values
    ae.bar(x0 - 0.12, sun, 0.12, color=[F.REG_COL[r] for r in F.REG_ORDER], alpha=0.95 if k == "on" else 0.55,
           label=None)
    ae.bar(x0, cal, 0.12, color="0.7", hatch="////" if k == "wd" else None, edgecolor="0.45", lw=0.5)
    ae.scatter(x0 + 0.12, tot, marker="D", s=10, c="k", zorder=4)
    for xi in x0:
        ae.text(xi, -0.03, "on" if k == "on" else "wd", ha="center", va="top", color="0.3",
                transform=ae.get_xaxis_transform(), clip_on=False)
ae.axhline(0, color=F.GREY, lw=0.5)
ae.set_xticks(xs); ae.set_xticklabels([F.REG_NAME[r] for r in F.REG_ORDER])
ae.tick_params(axis="x", length=0, pad=13)
ae.set_ylim(-15.5, 14.5); ae.set_yticks([-10, 0, 10]); ae.set_yticklabels(["−10", "0", "10"])
ae.set_ylabel("8 ka − 0 ka (days)")
ae.axvline(4.5, color=F.GREY, lw=0.5, ls="--")
He = [plt.Rectangle((0, 0), 1, 1, color="0.35"), plt.Rectangle((0, 0), 1, 1, fc="0.7", ec="0.45", lw=0.5),
      Line2D([], [], ls="", marker="D", ms=3, mfc="k", mec="k")]
ae.legend(He, ["relative to the sun (solar longitude)", "calendar (orbital speed)", "days after the vernal equinox"],
          loc="lower left", ncol=3, handlelength=1.2, handletextpad=0.4, columnspacing=1.0,
          bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.2)
F.panel_label(ae, "e", x=-0.085, y=1.0)
stem = HERE / ("fig_ens" if scn == "ssp585" else "fig_ens_ssp245")
F.save_exact(fig, stem)
print("saved", stem)
