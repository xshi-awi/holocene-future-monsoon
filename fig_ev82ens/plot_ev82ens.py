#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
import sigtest
EV, PRE, POST = (1610, 1680), (1520, 1600), (1700, 1780)
M = pd.read_csv(ROOT / "tab_ens/members.csv")
V = M[M.vote & (M.family == "P") & (M.kind == "yearly")][["region", "defn"]].drop_duplicates()
rows = []
for r in F.REG_ORDER:
    A = pd.read_csv(ROOT / f"data_ens/{r}/annual_holo.csv")
    for d in V[V.region == r].defn:
        g = A[A.defn == d]
        for var in ("on_dVE", "wd_dVE", "len"):
            pre = g[g.year.between(*PRE)][var].values
            for lab, w in (("event", EV), ("after", POST)):
                t = sigtest.welch_neff(pre, g[g.year.between(*w)][var].values)
                rows.append(dict(region=r, defn=d, var=var, comp=lab, delta=t["delta"], p=t["p"]))
T = pd.DataFrame(rows).dropna(subset=["delta"])
T.to_csv(HERE / "members_ev82.csv", index=False, float_format="%.3f")


def verdict(g):
    x, p = g.delta.values, g.p.values; n = len(x); sig = p < 0.05
    npos, nneg = (x > 0).sum(), (x < 0).sum(); s = 1 if npos >= nneg else -1
    share = max(npos, nneg) / n
    smaj = (sig & (np.sign(x) == s)).sum(); smin = (sig & (np.sign(x) == -s)).sum()
    if share >= 0.8 and smaj >= n / 2 and smin == 0:
        v = "consensus"
    elif share >= 2 / 3 and smaj >= 2 and smin == 0:
        v = "majority"
    elif share >= 2 / 3:
        v = "lean"
    else:
        v = "divergent"
    return pd.Series(dict(n=n, n_pos=npos, n_neg=nneg, sig_major=smaj, sig_minor=smin, median=np.median(x), verdict=v))


VD = T.groupby(["comp", "region", "var"]).apply(verdict).reset_index()
VD.to_csv(HERE / "verdict_ev82.csv", index=False, float_format="%.3f")
print(VD[VD.comp == "event"].to_string(index=False))
SYM = {"consensus": dict(marker="D", mfc="k"), "majority": dict(marker="D", mfc="w"),
       "lean": dict(marker="o", mfc="w"), "divergent": dict(marker="x", mfc="k")}
W, H = 160, 86
fig = plt.figure(figsize=(W * F.XS * F.MM, H * F.MM))
X0, X1, PG = 17.5, 152.0, 7.0
PW = (X1 - X0 - 2 * PG) / 3
YD, HD = 11.0, 52.0
fig.text(0.5, 1 - 1.5 / H, "8.2 ka event (8.19–8.12 ka) minus pre-event (8.28–8.20 ka)", ha="center", va="top",
         fontweight="bold")
axs = []
for k in range(3):
    axs.append(fig.add_axes(F.mm_rect(fig, X0 + k * (PW + PG), YD, PW, HD), sharey=axs[0] if k else None))
for a in axs[1:]:
    a.tick_params(labelleft=False)
for k, (ax, (var, title)) in enumerate(zip(axs, (("on_dVE", "Onset"), ("wd_dVE", "Withdrawal"), ("len", "Rainy-season length")))):
    for y, r in enumerate(F.REG_ORDER):
        g = T[(T.region == r) & (T["var"] == var) & (T.comp == "event")]
        jit = np.linspace(-0.22, 0.22, max(len(g), 1))
        sig = g.p.values < 0.05
        ax.scatter(g.delta.values, y + jit[:len(g)], s=9, c=np.where(sig, F.REG_COL[r], "white"),
                   edgecolors=F.REG_COL[r], linewidths=0.6, zorder=3)
        if len(g):
            ax.plot([np.median(g.delta)] * 2, [y - 0.32, y + 0.32], color="k", lw=1.4, zorder=4)
            v = VD[(VD.comp == "event") & (VD.region == r) & (VD["var"] == var)].verdict.iloc[0]
            ax.plot([1.08], [y], ls="", ms=3.8, mec="k", mew=0.7, transform=ax.get_yaxis_transform(), clip_on=False, **SYM[v])
        rd = g[g.defn == "exist_regdef"]
        if len(rd):
            ax.scatter(rd.delta, [y], marker="*", s=34, c="k", zorder=5, linewidths=0)
        ga = T[(T.region == r) & (T["var"] == var) & (T.comp == "after")]
        if len(ga):
            ax.scatter([np.median(ga.delta)], [y + 0.36], marker="v", s=16, facecolors="white", edgecolors="k",
                       linewidths=0.7, zorder=6)
    ax.axvline(0, color=F.GREY, lw=0.5, zorder=1)
    ax.axhline(4.5, color=F.GREY, lw=0.5, ls="--")
    ax.set_title(title)
    ax.set_xlim(-11, 11); ax.set_xticks([-10, -5, 0, 5, 10]); ax.set_xticklabels(["−10", "−5", "0", "5", "10"])
    ax.set_xlabel("Change (days)")
    F.panel_label(ax, "abc"[k], x=-0.03, y=1.02)
axs[0].set_yticks(range(8)); axs[0].set_yticklabels([F.REG_NAME[r] for r in F.REG_ORDER])
axs[0].tick_params(axis="y", length=0); axs[0].invert_yaxis()
lo = T[T.comp == "event"].delta
print("event deltas range", lo.min(), lo.max(), "after medians", T[T.comp == "after"].groupby(["region", "var"]).delta.median().abs().max())
H1 = [Line2D([], [], ls="", marker="o", ms=3.5, mfc="0.3", mec="0.3", label="definition, p < 0.05"),
      Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec="0.3", label="definition, not significant"),
      Line2D([], [], ls="", marker="|", ms=7, mec="k", mew=1.4, label="median, event"),
      Line2D([], [], ls="", marker="*", ms=6, mfc="k", mec="k", label="region-specific definition"),
      Line2D([], [], ls="", marker="v", ms=4, mfc="w", mec="k", label="median, recovery (8.10–8.02 ka)")]
yl = 1 - (YD + HD + 9.0) / H
fig.legend(handles=H1, loc="upper left", bbox_to_anchor=(0.5 / W, yl), ncol=2, handletextpad=0.3,
           columnspacing=1.2, borderaxespad=0, labelspacing=0.35)
HV = [Line2D([], [], ls="", ms=3.8, mec="k", mew=0.7, label=k, **v) for k, v in SYM.items()]
fig.legend(handles=HV, loc="upper right", bbox_to_anchor=(1 - 0.5 / W, yl), ncol=2, handletextpad=0.3,
           columnspacing=1.0, title="verdict, event (right of each panel)", borderaxespad=0, labelspacing=0.35)
F.save_exact(fig, HERE / "fig_ev82ens")
print("saved")
