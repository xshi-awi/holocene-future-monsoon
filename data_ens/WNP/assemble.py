#!/usr/bin/env python3
import sys
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wnpcore as W
from wnpcore import enslib
ROOT = W.ROOT
COLS = ["year", "src", "region", "defn", "kind", "on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]
REG = "WNP"

DOI = {"WL02": "10.1175/1520-0442(2002)015<0386:RSOTAP>2.0.CO;2", "KU06": "10.2151/jmsj.84.247",
       "LM01": "10.1175/1520-0442(2001)014<4308:IVOTRS>2.0.CO;2", "NM16": "10.1002/2016GL068409",
       "SA14": "10.1007/s00382-014-2099-3", "DUN16": "10.1002/2016JD025428", "B17": "10.3389/feart.2017.00014",
       "ZW08": "10.1002/joc.1659"}
WWBOX = "Wu & Wang (2000) box 10-20N, 120-160E, all 132 T63 cells (ocean; = cells['regdef'])"
RBOX = "unified R domain: primary (0 ka W&D) x [5,20)N x [105,150)E, 115 cells (12 land)"
PER_P = "holo, holo75, fut585, fut245, hist, fut585r, fut245r, holo33"
DEFS = [
    dict(defn="exist_regdef", family="P", kind="clim", vote=1, method="WL02-RR",
         short_desc="Wang & LinHo RR: mean + 12 harmonics of the pentad climatology, RR = R - R_Jan; onset first "
                    "pentad RR >= 5 mm/day, withdrawal first pentad after the peak with RR < 5; area-weighted median",
         domain=WWBOX, source="Wang B., LinHo 2002, J. Climate 15, 386-398 (box: Wu & Wang 2000, J. Climate 13)",
         doi=DOI["WL02"],
         threshold_note="5 mm/day above the January mean kept as in the paper; WW-box RR peaks at ~9 "
                        "mm/day at 0 ka, so it is crossed in every year; semi-absolute: a wetter January (R_Jan 8 ka 4.1, "
                        "7.5 ka 4.0 vs 0 ka 3.2 mm/day) delays the crossing", periods=PER_P),
    dict(defn="KU06_WW", family="P", kind="clim", vote=1, method="KU06-NPI",
         short_desc="Kitoh & Uchiyama NPI = (P - Pmin)/(Pmax - Pmin) of the mean + 12 harmonics after 3x3 spatial "
                    "smoothing; cells with Pmax in Mar-Sep; onset first pentad NPI > 0.618, withdrawal first pentad "
                    "after onset with NPI < 0.618; median", domain=WWBOX + " (+1-cell halo for smoothing)",
         source="Kitoh A., Uchiyama T. 2006, J. Meteor. Soc. Japan 84, 247-258", doi=DOI["KU06"],
         threshold_note="relative (golden ratio), no rescaling; nine-point smooth filter with 3x3 equal weights "
                        "(weights set in this study)", periods=PER_P),
    dict(defn="LM01_WW", family="P", kind="yearly", vote=1, method="cumanom-regional",
         short_desc="cumulative anomaly of the area-mean daily rain from 1 Jan against the moving annual mean; onset "
                    "day after the minimum (not in the last 91 days), withdrawal day of the maximum after onset",
         domain=WWBOX + ", area mean", source="Liebmann B., Marengo J.A. 2001, J. Climate 14 (NH 1-Jan form: Noska & "
                                             "Misra 2016, GRL 43)", doi=DOI["LM01"],
         threshold_note="no threshold", periods=PER_P),
    dict(defn="SA14_WW", family="P", kind="yearly", vote=1, method="fracacc",
         short_desc="fractional accumulation of the calendar-year area-mean rain: onset first day >= 0.2, "
                    "withdrawal first day >= 0.8 (p0.2 / p0.8, daily instead of pentads)",
         domain=WWBOX + ", area mean", source="Sperber K.R., Annamalai H. 2014, Clim. Dyn. 43, 3219-3244",
         doi=DOI["SA14"],
         threshold_note="dimensionless; winter-spring rain (0 ka Jan-Apr ~2-4 mm/day) enters p0.2", periods=PER_P),
    dict(defn="DUN16_WW", family="P", kind="yearly", vote=1, method="cumanom-gridpoint",
         short_desc="Dunning et al. grid-point method: climatological ds/de from the moving daily climatology, yearly "
                    "cumulative anomaly from ds-50 to de+50, onset day after minimum, cessation maximum after onset; "
                    "cells with A2/A1 > 1 at 0 ka skipped (3); area-weighted median", domain=WWBOX,
         source="Dunning C.M., Black E.C.L., Allan R.P. 2016, JGR Atmos. 121, 11405-11424", doi=DOI["DUN16"], threshold_note="no threshold", periods=PER_P),
    dict(defn="B17_WW", family="P", kind="yearly", vote=1, method="B17core",
         short_desc="B17 core as data_unified/fused_pass.py: search windows from the first-harmonic minimum / maximum "
                    "of the moving climatology, cumulative anomaly, onset day after minimum, withdrawal maximum (first "
                    "274 days); area-weighted median over b17ok cells (129)", domain=WWBOX + " and b17ok",
         source="Bombardi R.J. et al. 2017, Front. Earth Sci. 5:14", doi=DOI["B17"],
         threshold_note="no threshold; the Bombardi & Carvalho 2009 derivative-persistence step is not implemented "
                        "(core version only)", periods=PER_P),
    dict(defn="exist_R1_sens", family="P", kind="yearly", vote=0, method="cumanom-regional",
         short_desc="unified R1 (NM16 cumulative anomaly) on the primary mask; domain variant of LM01_WW",
         domain=RBOX, source="Noska R., Misra V. 2016, GRL 43, 4547-4554", doi=DOI["NM16"],
         threshold_note="no threshold", periods=PER_P),
    dict(defn="exist_R2_sens", family="P", kind="yearly", vote=0, method="fracacc",
         short_desc="unified R2 (fractional accumulation 20/80) on the primary mask; domain variant of SA14_WW",
         domain=RBOX, source="Sperber K.R., Annamalai H. 2014, Clim. Dyn. 43", doi=DOI["SA14"],
         threshold_note="dimensionless", periods=PER_P),
    dict(defn="exist_R3_sens", family="P", kind="clim", vote=0, method="WL02-RR",
         short_desc="unified R3 (Zhang & Wang RR, = WL02 rule) median over b17ok cells of the primary mask; domain "
                    "variant of exist_regdef", domain=RBOX + " and b17ok (115)",
         source="Zhang S., Wang B. 2008, Int. J. Climatol. 28, 1563-1578", doi=DOI["ZW08"],
         threshold_note="as exist_regdef", periods=PER_P),
    dict(defn="exist_R4_sens", family="P", kind="yearly", vote=0, method="B17core",
         short_desc="unified R4 (B17 core) median over b17ok cells of the primary mask; domain variant of B17_WW",
         domain=RBOX + " and b17ok (115)", source="Bombardi R.J. et al. 2017, Front. Earth Sci. 5:14",
         doi=DOI["B17"], threshold_note="as B17_WW", periods=PER_P),
]
META = pd.DataFrame(DEFS)


def std(df, src, name, kind):
    out = enslib.annual_frame(REG, src, name, df.year.values, df.on_cal.values, df.wd_cal.values, kind=kind)
    return out[COLS]


def existing(src):
    fr = []
    r = pd.read_csv(ROOT / f"data_regdef/regdef_annual_{src}.csv"); r = r[r.region == REG]
    fr.append(std(r, src, "exist_regdef", "clim"))
    u = pd.read_csv(ROOT / f"tab_coherence/regional_annual_{src.replace('fut_', '')}.csv")
    u = u[(u.region == REG) & (u["mask"] == "primary")]
    for k in "1234":
        x = u.rename(columns={f"R{k}on": "on_cal", f"R{k}wd": "wd_cal"})
        fr.append(std(x, src, f"exist_R{k}_sens", "clim" if k == "3" else "yearly"))
    return fr


def build():
    ann, checks = {}, []
    for src in enslib.SRCS:
        fr = existing(src)
        p = pd.read_csv(HERE / f"p_annual_{src}.csv")
        p = p[~p.defn.isin(["regdef_recomputed", "R3_recomputed"])][COLS].copy()
        bad = p.len <= 0
        checks.append(f"{src}: years with len <= 0 set to NaN: {p[bad].groupby('defn').size().to_dict()}")
        p.loc[bad, ["on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]] = np.nan
        fr.append(p)
        a = pd.concat(fr, ignore_index=True)
        a.to_csv(HERE / f"annual_{src}.csv", index=False, float_format="%.3f")
        ann[src] = a
    return ann, checks


def all_deltas(ann):
    A = pd.concat(ann.values(), ignore_index=True)
    D = enslib.deltas(A)
    cl = pd.read_csv(HERE / "p_clim_deltas.csv")
    ym = D[D.kind == "clim"].set_index(["defn", "period", "var"]).delta.rename("delta_ymean")
    cl = cl.join(ym, on=["defn", "period", "var"])
    D = pd.concat([D[D.kind == "yearly"], cl], ignore_index=True)
    D = D[np.isfinite(D.delta)].merge(META[["defn", "family", "vote"]], on="defn", how="left")
    return D.sort_values(["family", "defn", "period", "var"])


def consistency(D):
    rows = []
    for per in ("holo", "holo75", "fut585", "fut245", "fut585r", "holo33"):
        for var in ("on_dVE", "wd_dVE", "len"):
            for st, fams in (("P", ["P"]),):
                x = D[(D.period == per) & (D["var"] == var) & (D.vote == 1) & D.family.isin(fams)
                      & np.isfinite(D.delta)]
                n = len(x); pos = int((x.delta > 0).sum()); neg = int((x.delta < 0).sum())
                sig = x.p < 0.05
                rows.append(dict(period=per, var=var, set=st, n=n, n_pos=pos, n_neg=neg,
                                 n_sig_pos=int((sig & (x.delta > 0)).sum()), n_sig_neg=int((sig & (x.delta < 0)).sum()),
                                 sign_agree=max(pos, neg) / n if n else np.nan,
                                 median=x.delta.median() if n else np.nan,
                                 iqr=(x.delta.quantile(.75) - x.delta.quantile(.25)) if n else np.nan,
                                 min=x.delta.min() if n else np.nan, max=x.delta.max() if n else np.nan,
                                 members=" ".join(f"{d}{v:+.1f}{'*' if s else ''}" for d, v, s in
                                                  zip(x.defn, x.delta, sig))))
    return pd.DataFrame(rows)


def century(s):
    y = s.index.values; c = np.where(y // 100 == 98, 97, y // 100)
    g = s.groupby(c)
    m = g.mean(); n = g.count()
    return m[n >= 50]


def corr(ann):
    A = {s: a.copy() for s, a in ann.items()}
    kinds = pd.concat(ann.values()).groupby("defn").kind.first()
    defs = sorted(kinds.index)
    rows = []
    h = A["holo"]; f = A["fut_ssp585"]
    for var in ("on_cal", "wd_cal"):
        col = var.replace("_cal", "_dVE")
        H = h.pivot(index="year", columns="defn", values=col)
        Hd = H - pd.DataFrame(enslib.moving(H.values, H.index.values, "holo"), index=H.index, columns=H.columns)
        Hc = H.apply(century)
        Fa = f.pivot(index="year", columns="defn", values=col)
        Fm = pd.DataFrame(enslib.moving(Fa.values, Fa.index.values, "fut_ssp585"), index=Fa.index, columns=Fa.columns)
        F = Fa.loc[1953:2099]; Fd = (Fa - Fm).loc[1953:2099]
        for i, a in enumerate(defs):
            for b in defs[i + 1:]:
                r = dict(var=var[:2], defn_a=a, defn_b=b, kind_a=kinds[a], kind_b=kinds[b])
                yearly = kinds[a] == "yearly" and kinds[b] == "yearly"
                for key, T, ok in (("holo_yr_dt101", Hd, yearly), ("holo_cent", Hc, True),
                                   ("ssp585_yr", F, yearly), ("ssp585_yr_dt31", Fd, yearly)):
                    if ok and a in T and b in T:
                        x = T[[a, b]].dropna()
                        r[f"r_{key}"] = x[a].corr(x[b]) if len(x) > 5 and x[a].std() > 0 and x[b].std() > 0 else np.nan
                        r[f"n_{key}"] = len(x)
                    else:
                        r[f"r_{key}"] = np.nan; r[f"n_{key}"] = 0
                rows.append(r)
    return pd.DataFrame(rows)


def figure(D):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pers = ["holo", "holo75", "fut585", "fut245", "fut585r", "holo33"]

    def ka(wn):
        return f"{int(wn[2:]) / 10:g} ka"
    titles = {"holo": f"{ka(enslib.PERIODS['holo'][2])} - 0 ka", "holo75": f"{ka(enslib.PERIODS['holo75'][2])} - 0 ka (SI)",
              "fut585": "SSP5-8.5 2070-99 - 0 ka", "fut245": "SSP2-4.5 2070-99 - 0 ka",
              "fut585r": "SSP5-8.5 2070-99 - 1985-2014", "holo33": "6.2-5.2 ka - 1.3-0.1 ka (33 dec.)"}
    vlab = {"on_dVE": "onset", "wd_dVE": "withdrawal", "len": "season length"}
    col = {"P": "#1f77b4"}
    order = list(META.sort_values(["family", "vote"], ascending=[True, False]).defn)
    fig, ax = plt.subplots(3, len(pers), figsize=(3.2 * len(pers), 9.5), sharey=True)
    for j, per in enumerate(pers):
        for i, var in enumerate(("on_dVE", "wd_dVE", "len")):
            a = ax[i, j]
            for k, d in enumerate(order):
                x = D[(D.defn == d) & (D.period == per) & (D["var"] == var)]
                if len(x) == 0 or not np.isfinite(x.delta.iloc[0]):
                    continue
                fam = META.set_index("defn").family[d]; sens = d.endswith("_sens")
                se = x.se.iloc[0]
                a.errorbar(x.delta.iloc[0], k, xerr=1.96 * se if np.isfinite(se) else None, fmt="o" if not sens else "s",
                           mfc=col[fam] if not sens else "white", mec=col[fam], ecolor=col[fam], ms=5, capsize=2)
            a.axvline(0, color="0.5", lw=0.8)
            a.set_title(f"{vlab[var]}: {titles[per]}", fontsize=8)
            a.tick_params(labelsize=7)
            if i == 2:
                a.set_xlabel("change (days)", fontsize=8)
    ax[0, 0].set_yticks(range(len(order))); ax[0, 0].set_yticklabels(order, fontsize=7)
    ax[0, 0].invert_yaxis()
    fig.suptitle("WNP onset/withdrawal ensemble (days after VE; +- 1.96 se; filled = voting member, open = _sens).", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "ens_WNP.png", dpi=130)


if __name__ == "__main__":
    ann, checks = build()
    D = all_deltas(ann)
    D.to_csv(HERE / "deltas.csv", index=False, float_format="%.4f")
    meta = META.copy(); meta["cells_domain"] = meta.pop("domain")
    meta[["defn", "family", "kind", "vote", "method", "short_desc", "cells_domain", "source", "doi",
          "threshold_note", "periods"]].rename(columns={"periods": "periods_available"}).to_csv(HERE / "defs.csv", index=False)
    consistency(D).to_csv(HERE / "consistency.csv", index=False, float_format="%.3f")
    corr(ann).to_csv(HERE / "corr.csv", index=False, float_format="%.3f")
    figure(D)
    (HERE / "assemble_check.txt").write_text("\n".join(checks) + "\n")
    print("\n".join(checks))
