#!/usr/bin/env python3
import numpy as np, pandas as pd
from samlib import HERE, REG, enslib

FAM_COL = {"P": "#1f77b4"}
GANBOX = "Gan box 20-10S, 60-50W, 36 land cells (= data_regdef SAM cells)"
SECTOR = "R1-R4 domain: primary (0 ka W&D) in 30S-0, 90-30W, 270 cells, all b17ok"
D_GAN04 = "10.1175/1520-0442(2004)017<0047:TSAMCA>2.0.CO;2"
D_LM01 = "10.1175/1520-0442(2001)014<4308:IVOTRS>2.0.CO;2"
D_MAR01 = "10.1175/1520-0442(2001)014<0833:OAEOTR>2.0.CO;2"
ALLP = "holo, holo75, fut585, fut245, hist, fut585r, fut245r, holo33"
WMP = "fut585r, fut245r, holo33"
MP = "fut585r, fut245r"
QM = ("0 ka quantile-mapped: obs fraction of days above the threshold in Gan 2004 Fig. 2 (WCB 1979-95, "
      "31-day smoothed, digitised) applied to the 0 ka Gan-box 31-day smoothed climatology")
META = {
    "exist_regdef": ("P", "region-specific definition, Liebmann & Marengo 2001 anomalous accumulation on the area mean, frame 1 Jul, "
                     "pbar = moving calendar-year mean, onset = day after min (not in last 91 d), wd = max after onset",
                     GANBOX, "Liebmann & Marengo 2001 J. Climate 14, 4308-4318 (box: Gan et al. 2004)", D_LM01,
                     "no threshold", ALLP),
    "exist_R1": ("P", "unified R1 (NM16 = LM01 on the area mean), frame 1 Jul; same method as exist_regdef on a wider domain",
                 SECTOR, "Noska & Misra 2016 GRL 43, 4547-4554 (LM01 family)", "10.1002/2016GL068409",
                 "no threshold", ALLP),
    "exist_R2": ("P", "unified R2: frame-year (Jul-Jun) cumulative fraction of the area-mean rain reaches 20 % / 80 %",
                 SECTOR, "Sperber & Annamalai 2014 Clim. Dyn. 43, 3219-3244", "10.1007/s00382-014-2099-3",
                 "fraction 0.2/0.8, no rain threshold", ALLP),
    "exist_R3": ("P", "unified R3: Zhang & Wang 2008 RR = R - R_Jul >= 5 mm/day on 12-harmonic pentad climatology, "
                 "weighted median of local dates; climatological (kind=clim)", SECTOR,
                 "Zhang & Wang 2008 IJC 28, 1563-1578", "10.1002/joc.1659", "absolute 5 mm/day RR (as in the paper)", ALLP),
    "exist_R4": ("P", "unified R4: B17 core = first-harmonic t0 + LM01 extremum per cell (not the derivative rule), "
                 "weighted median", SECTOR, "Bombardi et al. 2017 Front. Earth Sci. 5:14 (t0) + LM01",
                 "10.3389/feart.2017.00014", "no threshold", ALLP),
    "LM07": ("P", "Liebmann et al. 2007 per cell: A = sum(R - pbar) over 365 d from 10 d before the climatological driest "
             "month (moving clim); onset = first day of the longest period with A above its value on the day before; "
             "end = max of A in that period; weighted median", GANBOX,
             "Liebmann et al. 2007 J. Climate 20, 2037-2050", "10.1175/JCLI4122.1", "no threshold", ALLP),
    "LM07_dom_sens": ("P", "LM07 on the R1-R4 domain (sensitivity; ~ exist_R4)", SECTOR,
                      "Liebmann et al. 2007", "10.1175/JCLI4122.1", "no threshold", ALLP),
    "B17": ("P", "Bombardi et al. 2017 per cell: from first-harmonic min (max) of the moving clim, first day the "
            "derivative of the 3-point smoothed accumulated anomaly turns positive (negative) and stays so 3 days; "
            "outliers (> 3 IQR from 101/31-yr moving median) removed; weighted median", GANBOX,
            "Bombardi et al. 2017 Front. Earth Sci. 5:14; Bombardi & Carvalho 2009 Clim. Dyn. 33, 893-916",
            "10.3389/feart.2017.00014", "no threshold (pc = moving annual mean)", ALLP),
    "B17_dom_sens": ("P", "B17 on the R1-R4 domain (sensitivity)", SECTOR, "Bombardi et al. 2017",
                     "10.3389/feart.2017.00014", "no threshold", ALLP),
    "GAN04P": ("P", "Gan et al. 2004 rainfall part only, Gan-box area-mean pentads: first pentad from 1 Aug with "
               "P > T and >= 6 of the next 8 pentads > T; demise mirrored (< T)", GANBOX,
               "Gan, Kousky & Ropelewski 2004 J. Climate 17, 47-66", D_GAN04,
               "T = 4.86 mm/day (4 mm/day " + QM + ")", ALLP),
    "GAN04P_abs_sens": ("P", "GAN04P with the paper's 4 mm/day", GANBOX, "Gan et al. 2004", D_GAN04,
                        "T = 4 mm/day absolute", ALLP),
    "GAN04P_mov_sens": ("P", "GAN04P with T quantile-mapped on the moving climatology (removes mean-rain change)",
                        GANBOX, "Gan et al. 2004", D_GAN04, "T moving (same quantile)", ALLP),
    "MAR01": ("P", "Marengo et al. 2001 on the Gan-box area mean: onset pentad P > T0 with >= 6 of the 8 preceding "
              "< Tlo and >= 6 of the 8 subsequent > Thi; end mirrored", GANBOX,
              "Marengo et al. 2001 J. Climate 14, 833-852", D_MAR01,
              "T0/Tlo/Thi = 4.86/4.05/5.67 mm/day (4/3.5/4.5 " + QM + "); 25-40 % of years have no date", ALLP),
    "MAR01_abs_sens": ("P", "MAR01 with 4/3.5/4.5 mm/day", GANBOX, "Marengo et al. 2001", D_MAR01,
                       "absolute 4/3.5/4.5", ALLP),
    "MAR01_mov_sens": ("P", "MAR01 with moving quantile-mapped thresholds", GANBOX, "Marengo et al. 2001", D_MAR01, "moving", ALLP),
    "NFR11": ("P", "Nieto-Ferreira & Rickenbach 2011 threshold track on the four 5x5 boxes of the Gan box: first "
              "pentad (search from 1 Jun of y to 30 Jun of y+1) with >= 6 of the next 8 >= T+0.5 (or >= 3 of next 8 >= 2T) and >= 6 of "
              "the preceding 8 <= T-0.5; median of boxes; onset only",
              GANBOX + " as four 5x5 boxes; T from SAMS domain 5N-30S, 75-35W land",
              "Nieto-Ferreira & Rickenbach 2011 IJC 31, 1309-1321", "10.1002/joc.2161",
              "T = 4.48 mm/day = 0 ka SAMS-domain mean rate (paper: 4.6 = GPCP domain mean)", ALLP),
    "NFR11_mov_sens": ("P", "NFR11 with T = moving SAMS-domain mean", GANBOX, "Nieto-Ferreira & Rickenbach 2011",
                       "10.1002/joc.2161", "T moving", ALLP),
}
NOTES = {
    "exist_R1": "dup_of=exist_regdef (same LM01 area-mean method, wider domain); kept as one of the unified R1-R4 definitions",
    "exist_R4": "LM07_dom_sens reproduces it to < 1 day in the mean",
    "B17": "demise fires at the first 5-day wet-season break after the harmonic maximum (~Feb), ~2 months before "
           "the LM family: distorted in this model",
    "MAR01": "end rule as in the paper; thresholds mapped to model-equivalent quantiles",
    "NFR11": "T set to the model SAMS-domain mean rate; onset only",
    "KOU88": "rule as described in Liebmann et al. 2007; end rule defined in this study by mirroring the onset rule",
}


def load(src):
    return pd.read_csv(HERE / f"annual_P_{src}.csv")


def main():
    A = {s: load(s) for s in enslib.SRCS}
    for s, df in A.items():
        df.to_csv(HERE / f"annual_{s}.csv", index=False, float_format="%.3f")
    allA = pd.concat(A.values(), ignore_index=True)
    names = sorted(allA.defn.unique(), key=lambda n: (list(META).index(n) if n in META else 99))
    rows = []
    for n in names:
        fam, desc, dom, src, doi, thr, per = META[n]
        rows.append(dict(defn=n, family=fam, vote=int(not n.endswith("_sens")), short_desc=desc, domain=dom,
                         source=src, doi=doi, threshold_note=thr, periods_available=per,
                         note=NOTES.get(n, "")))
    defs = pd.DataFrame(rows); defs.to_csv(HERE / "defs.csv", index=False)
    fam = defs.set_index("defn").family; vote = defs.set_index("defn").vote
    D = enslib.deltas(allA)
    r3 = pd.read_csv(HERE / "r3clim.csv")
    for _, r in r3.iterrows():
        m = (D.defn == "exist_R3") & (D.period == r.period) & (D["var"] == r["var"])
        D.loc[m, ["delta", "se", "p", "neff_ref", "neff_new", "mean_ref", "mean_new"]] = \
            [r.delta, r.se, r.p, r.neff_ref, r.neff_new, r.mean_ref, r.mean_new]
    D["family"] = D.defn.map(fam); D["vote"] = D.defn.map(vote)
    D = D[np.isfinite(D.delta)]
    D.to_csv(HERE / "deltas.csv", index=False, float_format="%.4g")
    crow = []
    for per in ("holo", "holo75", "fut585", "fut245", "fut585r", "holo33"):
        for var in ("on_dVE", "wd_dVE", "len"):
            for st, fams in (("P", ("P",)),):
                g = D[(D.period == per) & (D["var"] == var) & (D.vote == 1) & D.family.isin(fams)]
                x = g.delta.values; sig = g.p.values < 0.05
                n = len(x); npos = int((x > 0).sum()); nneg = int((x < 0).sum())
                crow.append(dict(period=per, var=var, set=st, n=n, n_pos=npos, n_neg=nneg,
                                 n_sig_pos=int(((x > 0) & sig).sum()), n_sig_neg=int(((x < 0) & sig).sum()),
                                 sign_agree=max(npos, nneg) / n if n else np.nan,
                                 median=np.median(x) if n else np.nan,
                                 iqr=(np.percentile(x, 75) - np.percentile(x, 25)) if n else np.nan,
                                 min=x.min() if n else np.nan, max=x.max() if n else np.nan,
                                 members=" ".join(f"{d}:{v:+.1f}{'*' if s else ''}"
                                                  for d, v, s in zip(g.defn, x, sig))))
    C = pd.DataFrame(crow); C.to_csv(HERE / "consistency.csv", index=False, float_format="%.3g")
    corr_rows = []
    H = A["holo"]; F = A["fut_ssp585"]
    kinds = allA.groupby("defn").kind.first()
    for var in ("on_dVE", "wd_dVE"):
        ph = H.pivot(index="year", columns="defn", values=var)
        yrs = ph.index.values
        anom = pd.DataFrame({k: ph[k].values - enslib.moving(ph[k].values, yrs, "holo") for k in ph}, index=yrs)
        cy = np.where(yrs // 100 == 98, 97, yrs // 100)
        cen = ph.groupby(cy).agg(lambda s: s.mean() if s.notna().sum() >= 8 else np.nan)
        pf = F[(F.year >= 1953) & (F.year <= 2099)].pivot(index="year", columns="defn", values=var)
        pfd = pd.DataFrame({k: pf[k].values - enslib.moving(pf[k].values, pf.index.values, "fut_ssp585")
                            for k in pf}, index=pf.index)
        cols = [n for n in names if n in ph.columns or n in pf.columns]
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                for scale, T, clim_ok in (("holo_interannual", anom, False), ("holo_centennial", cen, True),
                                          ("ssp585_yearly", pf, False), ("ssp585_interannual_detrended", pfd, False)):
                    if a not in T or b not in T:
                        continue
                    if not clim_ok and "clim" in (kinds[a], kinds[b]):
                        continue
                    ok = T[a].notna() & T[b].notna()
                    if ok.sum() < 8:
                        continue
                    r = np.corrcoef(T[a][ok], T[b][ok])[0, 1]
                    corr_rows.append(dict(def1=a, def2=b, var=var.replace("_dVE", ""), scale=scale, r=r, n=int(ok.sum())))
    pd.DataFrame(corr_rows).to_csv(HERE / "corr.csv", index=False, float_format="%.3f")
    plot(D, defs)
    print(C[C.set == "P"].drop(columns="members").round(2).to_string())


def ka(wname):
    _, a, b = enslib.WIN[wname]
    return {"ka80": "8 ka", "ka75": "7.5 ka"}.get(wname, f"my{a}-{b}")


def plot(D, defs):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pers = [("holo", f"{ka(enslib.PERIODS['holo'][2])} - 0 ka"), ("holo75", f"{ka(enslib.PERIODS['holo75'][2])} - 0 ka (SI)"),
            ("fut585", "SSP5-8.5 2070-99 - 0 ka"), ("fut245", "SSP2-4.5 2070-99 - 0 ka"),
            ("fut585r", "SSP5-8.5 2070-99 - 1985-2014"), ("holo33", "6.2-5.2 ka - 1.3-0.1 ka (33 decades)")]
    vars_ = [("on_dVE", "onset"), ("wd_dVE", "withdrawal"), ("len", "length")]
    order = [d for d in defs.defn if not d.endswith("litret_sens")]
    fig, axs = plt.subplots(len(pers), 3, figsize=(12, 3.0 * len(pers) + 1), sharey=True)
    ypos = {d: i for i, d in enumerate(order[::-1])}
    for r, (per, plab) in enumerate(pers):
        for c, (v, vlab) in enumerate(vars_):
            ax = axs[r, c]
            g = D[(D.period == per) & (D["var"] == v)]
            for _, x in g.iterrows():
                if x.defn not in ypos:
                    continue
                y = ypos[x.defn]; col = FAM_COL[x.family]; sens = x.vote == 0
                e = 1.96 * x.se if np.isfinite(x.se) else 0
                ax.errorbar(x.delta, y, xerr=e, fmt="o" if not sens else "s", ms=4 if not sens else 3,
                            color=col, mfc=col if not sens else "white", lw=1, alpha=1 if not sens else 0.7)
            ax.axvline(0, color="0.5", lw=0.6)
            ax.set_yticks(range(len(order))); ax.set_yticklabels(order[::-1], fontsize=7)
            ax.tick_params(axis="x", labelsize=8)
            if r == 0:
                ax.set_title(vlab, fontsize=10)
            if c == 0:
                ax.set_ylabel(plab, fontsize=9)
            if r == len(pers) - 1:
                ax.set_xlabel("change (days; +-1.96 se)", fontsize=8)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=FAM_COL[f], marker="o", ls="", label=f"{f} class") for f in FAM_COL]
    h.append(Line2D([], [], color="0.3", marker="s", mfc="white", ls="", label="sensitivity (no vote)"))
    fig.suptitle("SAM onset/withdrawal ensemble: changes in days after the vernal equinox",
                 y=0.998, fontsize=11)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(HERE / f"ens_{REG}.png", dpi=130)


if __name__ == "__main__":
    main()
