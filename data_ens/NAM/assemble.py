#!/usr/bin/env python3
import json
import numpy as np, pandas as pd
from scipy import stats
import nam_common as N
E = N.E
ROOT = N.HERE.parent.parent
SRCS = ("holo", "fut_ssp585", "fut_ssp245")
UNI = {"holo": "holo", "fut_ssp585": "ssp585", "fut_ssp245": "ssp245"}
COLS = ["year", "src", "region", "defn", "kind", "on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]
PER_CONS = ("holo", "holo75", "fut585", "fut245", "fut585r", "holo33")
VARS = ("on_dVE", "wd_dVE", "len")

PALL = "8.3 ka-2100 (holo, holo75, fut585, fut245, hist, fut585r, fut245r, holo33)"
PSSP = "1951-2100 only (fut585r, fut245r)"
DEFS = [
    ("exist_regdef", "P", True, "region-specific definition: grid-point cumulative anomaly (ds-50..de+50 from the moving climatology), onset = day after minimum, wd = maximum; area-weighted median",
     "core: 16 land cells 15-30N 110-95W with MJJAS share > 0.55 (data_regdef)", "Liebmann et al. 2008 J Clim 21; rule as Dunning et al. 2016 JGR 121", "10.1175/2007JCLI1762.1; 10.1002/2016JD025428",
     "no threshold (Dunning et al. 2016, the method implemented here)", PALL),
    ("exist_R1", "P", False, "unified R1 NM16: area-mean cumulative anomaly from 1 Jan, onset = day after minimum (not in last 91 d), wd = maximum after onset",
     "unified box 5-30N 120-60W cap primary (0 ka W&D domain), 79 % ocean", "Noska & Misra 2016 GRL 43", "10.1002/2016GL068409",
     "no threshold; same algorithm as lm01_core -> not voting (domain not representative)", PALL),
    ("exist_R2", "P", False, "unified R2: daily fractional accumulation of the calendar-year total reaches 0.2 / 0.8",
     "unified box cap primary, 79 % ocean", "Sperber & Annamalai 2014 Clim Dyn 43", "10.1007/s00382-014-2099-3",
     "no threshold; same algorithm as sa14_core -> not voting", PALL),
    ("exist_R3", "P", True, "unified R3: Zhang & Wang 2008 local relative-rainfall (12 harmonics, RR >= 5 mm/day) dates of the moving climatology, area-weighted median (kind clim, pentad-quantised)",
     "unified box cap primary cap b17ok", "Zhang & Wang 2008 IJC 28", "10.1002/joc.1659",
     "absolute 5 mm/day relative threshold; window changes = exact-window climatologies (tab_coherence/deltas.csv), no se/p", PALL.replace(", holo33", "")),
    ("exist_R4", "P", True, "unified R4: Bombardi et al. 2017 local yearly dates (core version), area-weighted median",
     "unified box cap primary cap b17ok", "Bombardi et al. 2017 Front Earth Sci 5", "10.3389/feart.2017.00014", "no threshold", PALL),
    ("lm01_core", "P", True, "cumulative anomaly of the core area mean from 1 Jan vs the moving climatological annual mean; onset = day after minimum (before 1 Oct), wd = maximum after onset",
     "core (16 cells), area mean", "Liebmann & Marengo 2001 J Clim 14", "10.1175/1520-0442(2001)014<4308:IVOTRS>2.0.CO;2",
     "no threshold; same algorithm as data_regdef SAS/AUS and unified R1", PALL),
    ("sa14_core", "P", True, "fractional accumulation of the calendar-year total (pentads); onset = first pentad >= 0.2, end = first pentad >= 0.8 (pentad mid-day)",
     "core (16 cells), area mean; paper box 20-37N 112-103W gives a March onset here (winter rain) -> sa14_box_sens", "Sperber & Annamalai 2014 Clim Dyn 43", "10.1007/s00382-014-2099-3",
     "no threshold (0.2/0.8 of annual total)", PALL),
    ("sa14_box_sens", "P", False, "as sa14_core on the paper's NAM box", "20-37N 112-103W, all cells (paper does not say land only)", "Sperber & Annamalai 2014", "10.1007/s00382-014-2099-3", "-", PALL),
    ("grantz07_core", "P", True, "day when 10 % / 90 % of the window total has accumulated; window 1 May-31 Oct anchored to the VE (encloses the core wet season)",
     "core (16 cells), area mean", "Grantz et al. 2007 J Clim 20", "10.1175/JCLI4091.1",
     "no threshold; paper window = Jul-Sep for AZ/NM stations, here widened to the core season", PALL),
    ("grantz07_JAS_sens", "P", False, "as grantz07_core with the paper's 1 Jul-30 Sep window (VE-anchored)", "core (16 cells)", "Grantz et al. 2007", "10.1175/JCLI4091.1",
     "JAS window truncates the June onset of the core", PALL),
    ("a12_core", "P", True, "onset pentad p: >= 6 of p+1..p+8 above and >= 6 of p-8..p-1 below the moving climatological annual-mean rate; retreat the reverse after onset; six relaxed to five where no date is found",
     "core (16 cells), area mean", "Arias, Fu & Mo 2012 J Clim 25", "10.1175/JCLI-D-11-00140.1",
     "relative threshold (annual mean); rule from the paper p. 4260 (subsequent pentads p+1..p+8, 6 -> 5 relaxation)", PALL),
    ("gf21", "P", True, "Haar-wavelet: onset = pentad of maximum sum over dilations a = 28..54 (step 2) of W(a,b); retreat = minimum after onset",
     "20-27N 110-103W (paper Fig. 1 box), all 12 cells", "Garcia-Franco, Osprey & Gray 2021 IJC 41", "10.1002/joc.7130",
     "no threshold; deviations: continuous 3-year pentad series (paper silent on edges); retreat searched after onset (model's wet-winter bias puts the global minimum before onset in 33 % of Holocene years)", PALL),
    ("gf21_core_sens", "P", False, "as gf21 on the core cells", "core (16 cells)", "Garcia-Franco et al. 2021", "10.1002/joc.7130", "-", PALL),
    ("g13_eq", "P", True, "threshold on the moving-window daily climatology: onset = first day from 1 Apr (VE-anchored) starting >= 3 days > T (kind clim); retreat undefined in this model",
     "20-27N 110-103W (the box Garcia-Franco et al. 2021 used for G13)", "Geil, Serra & Zeng 2013 J Clim 26", "10.1175/JCLI-D-13-00044.1",
     "T = 2.68 mm/day = 0 ka model quantile equal to the GPCP 1997-2018 quantile (0.66) of the original 1.3 mm/day; rule (1.3 mm/day, 3 d onset, 7 d retreat) as given in Garcia-Franco et al. 2021; applied to the climatology, retreat left NaN (model autumn/winter rain hovers at T)", PALL),
    ("g13_orig_sens", "P", False, "as g13_eq with T = 1.3 mm/day", "20-27N 110-103W", "Geil et al. 2013", "10.1175/JCLI-D-13-00044.1", "original absolute threshold", PALL),
    ("g13_gf21yr_sens", "P", False, "Garcia-Franco 2021 yearly pentad adaptation of G13: onset = first pentad > T, retreat = first of two pentads < T after onset",
     "20-27N 110-103W", "Garcia-Franco et al. 2021 / Geil et al. 2013", "10.1002/joc.7130", "T = 2.68; retreat falls in July (dry spells), not usable", PALL),
    ("higgins99_sw_eq", "P", True, "first day after 1 May (VE-anchored) starting >= 5 consecutive days with area-mean rain >= T; onset only",
     "SWMEX, the 9 grid points of the paper's Fig. 2: 13 T63 cells (7 land; 6 coastal sea cells for the 4 points whose box holds no T63 land cell)", "Higgins, Chen & Douglas 1999 J Clim 12", "10.1175/1520-0442(1999)012<0653:IVOTNA>2.0.CO;2",
     "T = 4.54 mm/day = model quantile of the GPCP quantile (0.64) of the original 2.0 mm/day, GPCP on the same grid boxes; rule p. 657, box Fig. 2", PALL),
    ("higgins99_sw_orig_sens", "P", False, "as higgins99_sw_eq with T = 2.0 mm/day", "SWMEX (Fig. 2 grid points, 13 cells)", "Higgins et al. 1999", "10.1175/1520-0442(1999)012<0653:IVOTNA>2.0.CO;2", "original threshold", PALL),
    ("higgins99_sw_mov_sens", "P", False, "as higgins99_sw_eq with T scaled each year by the moving annual mean / 0 ka annual mean", "SWMEX (Fig. 2 grid points, 13 cells)", "Higgins et al. 1999", "10.1175/1520-0442(1999)012<0653:IVOTNA>2.0.CO;2", "self-calibrating threshold", PALL),
    ("higgins99_nw_eq_sens", "P", False, "NWMEX: >= 5 days >= T after 1 May; T = 1.44 (quantile of the original 1.0)", "NWMEX, the 8 grid points of the paper's Fig. 2: 13 T63 land cells", "Higgins et al. 1999", "10.1175/1520-0442(1999)012<0653:IVOTNA>2.0.CO;2", "box from the paper's Fig. 2", PALL),
    ("higgins99_nw_orig_sens", "P", False, "NWMEX with T = 1.0 mm/day", "NWMEX (Fig. 2 grid points, 13 cells)", "Higgins et al. 1999", "10.1175/1520-0442(1999)012<0653:IVOTNA>2.0.CO;2", "original threshold", PALL),
]
DMETA = {d[0]: d for d in DEFS}
VOTE = {d[0] for d in DEFS if d[2]}


def exist_frames(src):
    rd = pd.read_csv(ROOT / "data_regdef" / f"regdef_annual_{src}.csv")
    rd = rd[rd.region == "NAM"].sort_values("year")
    f = [E.annual_frame("NAM", src, "exist_regdef", rd.year.values, rd.on_cal.values, rd.wd_cal.values)]
    chk = np.nanmax(np.abs(f[0].on_dVE.values - rd.on_dVE.values))
    assert chk < 2e-3, chk
    ua = pd.read_csv(ROOT / "tab_coherence" / f"regional_annual_{UNI[src]}.csv")
    ua = ua[(ua["mask"] == "primary") & (ua.region == "NAM")].sort_values("year")
    for k in "1234":
        f.append(E.annual_frame("NAM", src, f"exist_R{k}", ua.year.values, ua[f"R{k}on"].values,
                                ua[f"R{k}wd"].values, kind="clim" if k == "3" else "yearly"))
    return pd.concat(f, ignore_index=True)


def build_annual():
    A = {}
    for src in SRCS:
        parts = [pd.read_csv(N.HERE / f"p_annual_{src}.csv"), exist_frames(src)]
        df = pd.concat(parts, ignore_index=True)[COLS]
        df.to_csv(N.HERE / f"annual_{src}.csv", index=False, float_format="%.3f")
        A[src] = df
    return pd.concat(A.values(), ignore_index=True)


def clim_fix(D):
    cw = {}
    for src in SRCS:
        f = N.HERE / f"clim_windows_{src}.json"
        for k, v in json.load(open(f)).items():
            for w, x in v.items():
                cw[(k, w if src == "holo" else f"{w}_{src[-3:]}")] = x
    def wkey(w, src):
        return w if src == "holo" else f"{w}_{src[-3:]}"
    pw = {per: (wkey(wa, sa), wkey(wb, sb)) for per, (wa, sa, wb, sb) in E.PERIODS.items()}
    pw["holo33"] = ("h33late", "h33early")
    for k in {k for k, _ in cw}:
        for per, (a, b) in pw.items():
            A, B = cw[(k, a)], cw[(k, b)]
            d = B["on_dVE"] - A["on_dVE"]; qa, qb = A["on_var"], B["on_var"]; se = np.sqrt(qa + qb)
            dof = (qa + qb) ** 2 / (qa ** 2 / (A["n_eff"] - 1) + qb ** 2 / (B["n_eff"] - 1)) if se > 0 else np.nan
            p = float(2 * stats.t.sf(abs(d) / se, dof)) if se > 0 else (1.0 if d == 0 else 0.0)
            m = (D.defn == k) & (D.period == per) & (D["var"] == "on_dVE")
            D.loc[m, ["delta", "se", "p", "neff_ref", "neff_new", "mean_ref", "mean_new"]] = \
                [d, se, p, A["n_eff"], B["n_eff"], A["on_dVE"], B["on_dVE"]]
            D.loc[(D.defn == k) & (D.period == per) & (D["var"] != "on_dVE"), ["delta", "se", "p"]] = np.nan
    td = pd.read_csv(ROOT / "tab_coherence" / "deltas.csv")
    td = td[(td["mask"] == "primary") & (td.region == "NAM")].set_index("period")
    rw = json.load(open(N.HERE / "r3_windows.json"))
    r3 = {"fut585": td.loc["ssp585"], "fut245": td.loc["ssp245"], "hist": td.loc["hist"]}
    for per, (wa, sa, wb, sb) in E.PERIODS.items():
        if sa == sb == "holo":
            r3[per] = {f"R3{v}": rw[wb][v] - rw[wa][v] for v in ("on", "wd", "len")}
    for v, c in (("on_dVE", "R3on"), ("wd_dVE", "R3wd"), ("len", "R3len")):
        val = {k: r3[k][c] for k in r3}
        val["fut585r"] = val["fut585"] - val["hist"]
        val["fut245r"] = val["fut245"] - val["hist"]
        for per, x in val.items():
            m = (D.defn == "exist_R3") & (D.period == per) & (D["var"] == v)
            D.loc[m, ["delta", "se", "p"]] = [x, np.nan, np.nan]
        D.loc[(D.defn == "exist_R3") & (D.period == "holo33"), ["delta", "se", "p"]] = np.nan
    return D


def consistency(D):
    rows = []
    sets = {"P": [d for d in VOTE if DMETA[d][1] == "P"],
            "P_incl_dup": [d for d in DMETA if DMETA[d][1] == "P" and not d.endswith("_sens")],
            "P_core": [d for d in VOTE if DMETA[d][1] == "P" and not d.startswith("exist_R")]}
    for sname, mem in sets.items():
        for per in PER_CONS:
            for v in VARS:
                g = D[(D.period == per) & (D["var"] == v) & D.defn.isin(mem)].dropna(subset=["delta"])
                if g.empty:
                    continue
                x = g.delta.values; sig = (g.p < 0.05).values
                npos, nneg = int((x > 0).sum()), int((x < 0).sum())
                rows.append(dict(set=sname, period=per, var=v, n=len(x), n_pos=npos, n_neg=nneg,
                                 n_sig_pos=int(((x > 0) & sig).sum()), n_sig_neg=int(((x < 0) & sig).sum()),
                                 frac_major=max(npos, nneg) / len(x), median=np.median(x),
                                 iqr=np.subtract(*np.percentile(x, [75, 25])), min=x.min(), max=x.max(),
                                 members=" ".join(sorted(g.defn))))
    C = pd.DataFrame(rows)
    C.to_csv(N.HERE / "consistency.csv", index=False, float_format="%.3f")
    return C


def corr(A):
    mem = [d for d in DMETA if not d.endswith("_sens")]
    rows = []
    h = A[A.src == "holo"]; f = A[A.src == "fut_ssp585"]
    for v in ("on_cal", "wd_cal"):
        H = h.pivot(index="year", columns="defn", values=v).reindex(columns=[m for m in mem if m in set(h.defn)])
        F = f.pivot(index="year", columns="defn", values=v).reindex(columns=[m for m in mem if m in set(f.defn)])
        F = F[(F.index >= 1953) & (F.index <= 2099)]
        Hd = H - pd.DataFrame(E.moving(H.values, H.index.values, "holo"), index=H.index, columns=H.columns)
        Fd = F - pd.DataFrame(E.moving(F.values, F.index.values, "fut_ssp585"), index=F.index, columns=F.columns)
        cent = np.minimum(H.index.values // 100 * 100, 9700)
        Hc = H.groupby(cent).mean()
        scales = {"holo_interannual": Hd, "holo_centennial": Hc, "ssp585_yearly": F, "ssp585_yearly_detr31": Fd}
        for sc, X in scales.items():
            cols = [c for c in X.columns if X[c].notna().sum() > 10 and
                    (sc == "holo_centennial" or DMETA[c][0] not in ("g13_eq", "exist_R3"))]
            for i, a in enumerate(cols):
                for b in cols[i + 1:]:
                    ok = X[a].notna() & X[b].notna()
                    if ok.sum() < 10 or X[a][ok].std() == 0 or X[b][ok].std() == 0:
                        continue
                    rows.append(dict(scale=sc, var=v.split("_")[0], defn_a=a, defn_b=b,
                                     r=np.corrcoef(X[a][ok], X[b][ok])[0, 1], n=int(ok.sum())))
    R = pd.DataFrame(rows)
    R.to_csv(N.HERE / "corr.csv", index=False, float_format="%.3f")
    return R


def figure(D):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [d[0] for d in DEFS]
    pers = ("holo", "holo75", "fut585", "fut245", "fut585r")
    titles = {"holo": "8 ka − 0 ka", "holo75": "7.5 ka − 0 ka (SI)", "fut585": "SSP5-8.5 2070–99 − 0 ka",
              "fut245": "SSP2-4.5 2070–99 − 0 ka", "fut585r": "SSP5-8.5 2070–99 − 1985–2014"}
    col = {"P": "#1f5fa8"}
    fig, ax = plt.subplots(3, len(pers), figsize=(3.75 * len(pers), 13.5), sharey=True)
    y = np.arange(len(order))[::-1]
    for j, per in enumerate(pers):
        for i, v in enumerate(VARS):
            a = ax[i, j]; a.axvline(0, color="0.6", lw=0.8)
            r0 = D[(D.period == per) & (D["var"] == v) & ~D.defn.str.endswith("_sens")].dropna(subset=["delta"])
            ext = np.abs(r0.delta) + 1.96 * r0.se.fillna(0)
            lim = 1.15 * max(ext.max() if len(ext) else 10, 10)
            a.set_xlim(-lim, lim)
            for k, d in enumerate(order):
                r = D[(D.defn == d) & (D.period == per) & (D["var"] == v)]
                if r.empty or not np.isfinite(r.delta.iloc[0]):
                    continue
                x, se, p = r.delta.iloc[0], r.se.iloc[0], r.p.iloc[0]
                c = col[DMETA[d][1]]; vote = d in VOTE
                if abs(x) > lim:
                    a.plot(np.sign(x) * 0.97 * lim, y[k], ">" if x > 0 else "<", color=c, mfc="white", ms=6)
                    a.text(np.sign(x) * 0.9 * lim, y[k] + 0.3, f"{x:.0f}", ha="center", fontsize=6, color=c)
                    continue
                a.errorbar(x, y[k], xerr=1.96 * se if np.isfinite(se) else None, fmt="o", ms=5 if vote else 4,
                           color=c, mfc=c if vote else "white", ecolor=c, elinewidth=1, capsize=0)
                if np.isfinite(p) and p < 0.05:
                    a.text(x, y[k] + 0.25, "*", ha="center", va="bottom", fontsize=9, color=c)
            if i == 0:
                a.set_title(titles[per], fontsize=10)
            if j == 0:
                a.set_ylabel({"on_dVE": "onset (days after VE)", "wd_dVE": "withdrawal", "len": "season length"}[v])
            a.set_xlabel("Δ days" if i == 2 else "")
            a.grid(axis="x", color="0.92")
    for a in ax[:, 0]:
        a.set_yticks(y); a.set_yticklabels(order, fontsize=7)
    fig.suptitle("NAM onset/withdrawal ensemble: Δ ± 1.96 se; filled = voting member, open = "
                 "sensitivity or duplicate; * p < 0.05", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(N.HERE / "ens_NAM.png", dpi=130)


def main():
    A = build_annual()
    D = clim_fix(E.deltas(A))
    D.to_csv(N.HERE / "deltas.csv", index=False, float_format="%.4f")
    meta = pd.DataFrame(DEFS, columns=["defn", "family", "vote", "short_desc", "domain", "source", "doi",
                                       "threshold_note", "periods_available"])
    meta["kind"] = meta.defn.map(A.groupby("defn").kind.first())
    meta.to_csv(N.HERE / "defs.csv", index=False)
    missing = set(A.defn) - set(DMETA)
    assert not missing, missing
    C = consistency(D); corr(A); figure(D)
    print(C[C.set == "P"].drop(columns="members").to_string())


if __name__ == "__main__":
    main()
