#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
import figstyle as F
import defnames as DN

M = pd.read_csv(ROOT / "tab_ens/members.csv")
PAGES = {"fig_s2_regions1a": ("SAS", "EAS"), "fig_s2_regions1b": ("WNP", "NAF"),
         "fig_s3_regions2a": ("NAM", "SAM"), "fig_s3_regions2b": ("SAF", "AUS")}
GROUPS = [("Holocene", [("holo", "8 ka − 0 ka", "o", "k"),
                        ("holo75", "7.5 ka − 0 ka", "s", "#8C8C8C")]),
          ("Future, 2070–2099", [("fut585", "SSP5-8.5 − 0 ka", "o", "#B2182B"),
                                 ("fut245", "SSP2-4.5 − 0 ka", "s", "#E08214"),
                                 ("fut585r", "SSP5-8.5 − 1985–2014", "^", "#5E3C99")])]
VARS = [("on_dVE", "Onset"), ("wd_dVE", "Withdrawal"), ("len", "Length")]
FAMCOL = {"P": "k"}
RANK = {"P": 0}
W = 160.0
RP = 3.5
OFF = 0.3
PG, GG, XR = 2.6, 5.0, 3.0


def order(r):
    D = pd.read_csv(ROOT / f"data_ens/{r}/defs.csv")
    U = M[M.region == r][["defn", "family", "vote"]].drop_duplicates().set_index("defn")
    D = D[D.defn.isin(U.index)]
    d = pd.DataFrame({"defn": D.defn, "fam": D.defn.map(U.family).map(RANK), "nv": ~D.defn.map(U.vote).astype(bool)})
    d = d.sort_values(["fam", "nv"], kind="stable")
    return list(d.defn), U


def fit_ticks(ax, pw, over=1.0, gap=1.0):
    lo, hi = ax.get_xlim()
    mm = lambda v: (v - lo) / (hi - lo) * pw
    wid = lambda v: 1.6 * len(f"{v:g}")
    for nb in (5, 4, 3, 2, 1):
        t = [v for v in MaxNLocator(nbins=nb, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
             if wid(v) / 2 - over <= mm(v) <= pw - wid(v) / 2 + over]
        ok = len(t) >= 2 and all(mm(b) - mm(a) >= (wid(a) + wid(b)) / 2 + gap for a, b in zip(t[:-1], t[1:]))
        if ok:
            ax.set_xticks(t); ax.set_xlim(lo, hi)
            return
    ax.set_xticks([0] if lo < 0 < hi else []); ax.set_xlim(lo, hi)


def text_width_mm(fig, s, **kw):
    t = fig.text(0, 0, s, fontsize=F.FS, **kw)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4
    t.remove()
    return w


for stem, regs in PAGES.items():
    defs = {r: order(r) for r in regs}
    n = {r: len(defs[r][0]) for r in regs}
    HEAD, BT, BB = 16.5, 8.5, 10.0
    H = HEAD + sum(BT + n[r] * RP + BB for r in regs) + 1.0
    fig = plt.figure(figsize=(W * F.XS * F.MM, H * F.MM))
    LW = max(text_width_mm(fig, DN.name(r, d), fontweight="bold" if d == "exist_regdef" else "normal")
             for r in regs for d in defs[r][0])
    X0 = LW + 2.5
    PW = (W - X0 - XR - 5 * PG - GG) / 6
    xs = [X0 + k * (PW + PG) + (GG if k >= 3 else 0) for k in range(6)]
    for g, (gname, comps) in enumerate(GROUPS):
        xg = xs[3 * g]; wg = 3 * PW + 2 * PG
        fig.text((xg + wg / 2) / W, 1 - 1.0 / H, gname, ha="center", va="top", fontweight="bold")
        xg = 1.0 if g == 0 else xg
        hd = [Line2D([], [], ls="", marker=mk, ms=3.6, mfc=c, mec=c, mew=0.6, label=lab) for _, lab, mk, c in comps]
        fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(xg / W, 1 - 4.6 / H), ncol=1, borderaxespad=0,
                   handletextpad=0.2, labelspacing=0.15, handlelength=1.0)
    y = HEAD
    for b, r in enumerate(regs):
        dl, U = defs[r]
        ypos = {d: i for i, d in enumerate(dl)}
        fig.text(1.0 / W, 1 - y / H, F.REG_NAME[r], ha="left", va="top", fontweight="bold", color=F.REG_COL[r])
        yp = y + BT
        axs = []
        for k in range(6):
            ax = fig.add_axes(F.mm_rect(fig, xs[k], yp, PW, n[r] * RP), sharey=axs[0] if axs else None)
            axs.append(ax)
            gname, comps = GROUPS[k // 3]; var, vname = VARS[k % 3]
            ax.set_title(vname, pad=2)
            ax.axvline(0, color=F.GREY, lw=0.5, zorder=1)
            for j, (per, lab, mk, c) in enumerate(comps):
                g = M[(M.region == r) & (M.period == per) & (M["var"] == var)].dropna(subset=["delta"])
                for _, q in g.iterrows():
                    yy = ypos[q.defn] + (j - (len(comps) - 1) / 2) * OFF
                    filled = bool(U.loc[q.defn, "vote"])
                    if np.isfinite(q.se):
                        ax.plot([q.delta - 1.96 * q.se, q.delta + 1.96 * q.se], [yy, yy], color=c, lw=0.5,
                                zorder=2, solid_capstyle="butt")
                    ax.plot(q.delta, yy, ls="", marker=mk, ms=3.0 if mk != "^" else 3.3, mec=c,
                            mfc=c if filled else "white", mew=0.6, zorder=3)
            for i in range(1, len(dl)):
                if U.loc[dl[i], "family"] != U.loc[dl[i - 1], "family"]:
                    ax.axhline(i - 0.5, color="0.75", lw=0.5, zorder=0)
            ax.margins(x=0.08)
            ax.autoscale_view()
            fit_ticks(ax, PW)
            ax.tick_params(axis="y", length=0)
            if k:
                ax.tick_params(labelleft=False)
            if k % 3 == 1:
                ax.set_xlabel("Change (days)", labelpad=1)
        axs[0].set_ylim(len(dl) - 0.5, -0.5)
        axs[0].set_yticks(range(len(dl))); axs[0].set_yticklabels([DN.name(r, d) for d in dl])
        for tl, d in zip(axs[0].get_yticklabels(), dl):
            tl.set_color(FAMCOL[U.loc[d, "family"]])
            if d == "exist_regdef":
                tl.set_fontweight("bold")
        y = yp + n[r] * RP + BB
    print(stem, regs, "rows", n, "label width", round(LW, 1), "panel width", round(PW, 1), "height", round(H, 1))
    F.save_exact(fig, HERE / stem)
    plt.close(fig)
