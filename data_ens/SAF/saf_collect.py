#!/usr/bin/env python3
import numpy as np, pandas as pd
from saf_common import HERE, ROOT, REG, JUL1
import enslib

STD = ["year", "src", "region", "defn", "kind", "on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]
UNI = {"holo": "holo", "fut_ssp585": "ssp585", "fut_ssp245": "ssp245"}

U = "unified SAF box [30S,0) x [10E,50E) & primary (0 ka W&D), land and ocean, 234 cells"
DOM = "regdef domain: unified SAF box & land & primary, 172 cells (Dunning cells)"
DEFS = [
    ("exist_regdef", "P", "Dunning grid-point cumulative anomaly: climatological water season ds/de = min/max of "
     "C(d) from 1 Jan on the moving climatology; yearly A(D) from ds-50 to de+50; onset = day after min, cessation "
     "= max after min; A2/A1>1 cells skipped; weighted median", DOM,
     "Dunning, Black & Allan 2016, JGR Atmos 121:11405-11424", "10.1002/2016JD025428",
     "no threshold; moving climatology 101 yr (holo) / 31 yr (SSP) instead of a fixed record (Dunning et al. 2018 "
     "use a 20-yr moving window); region-specific definition", "all P periods"),
    ("exist_R1", "P", "NM16/LM01 area-mean cumulative anomaly from 1 Jul against the moving annual mean; onset = "
     "day after the minimum (not in the last 91 days), withdrawal = maximum after onset", U,
     "Noska & Misra 2016, GRL 43:4547-4554 (method of Liebmann & Marengo 2001)", "10.1002/2016GL068409",
     "no threshold", "all P periods"),
    ("exist_R2", "P", "fractional accumulation: day the Jul-Jun cumulative area-mean rain reaches 20% / 80% of "
     "that year's total (daily, not pentads)", U,
     "Sperber & Annamalai 2014, Clim Dyn 43:3219-3244", "10.1007/s00382-014-2099-3",
     "0.2/0.8; SA14 has no southern African domain; daily instead of "
     "pentad", "all P periods"),
    ("exist_R3", "P", "Zhang & Wang relative pentad rain RR = R - R_Jul >= 5 mm/day on 12-harmonic climatology "
     "(climatological definition, kind=clim; window changes from exact window climatologies, saf_r3clim.py); "
     "weighted median of b17ok cells", U + " (all b17ok)",
     "Zhang & Wang 2008, IJC 28:1563-1578", "10.1002/joc.1659",
     "absolute 5 mm/day RR threshold (mixes rain-amount change into timing); pentad dates, 5-day steps",
     "all P periods"),
    ("exist_R4", "P", "B17 core version: per cell LM01 extremes searched in a year starting at the moving-"
     "climatology first-harmonic min/max; weighted median of b17ok cells (B&C09 derivative test not implemented)",
     U + " (all b17ok)", "Bombardi et al. 2017, Front Earth Sci 5:14", "10.3389/feart.2017.00014",
     "no threshold; core version", "all P periods"),
    ("ROF20", "P", "per cell: day the Jul-Jun cumulative rain reaches 10% / 90% of that year's total; weighted "
     "median", DOM, "Roffe, Fitchett & Curtis 2020, Theor Appl Climatol 140:1331-1347", "10.1007/s00704-020-03162-y", "relative (no mm threshold; 10%/90% of cumulative annual rain); Jul-Jun year "
     "and per-cell-then-median aggregation defined in this study", "all P periods"),
    ("TAD05eq", "P", "Tadross agronomic onset: first day from 1 Jul with >= T25 in the 10 days ending that day and "
     ">= T20 in the next 20 days; cessation (Moeletsi & Walker 2012): last day of the Jul-Jun year with >= T25 in 10 "
     "days; per cell, weighted median", DOM,
     "Tadross, Hewitson & Usman 2005, J Climate 18:3356-3372; cessation Moeletsi & Walker 2012, Water SA 38(5)",
     "10.1175/JCLI3423.1; 10.4314/wsa.v38i5.17",
     "onset rule of Tadross et al. 2005 as in Moeletsi & Walker 2012, cessation rule of Moeletsi & Walker 2012, Jul-Jun years; "
     "model-equivalent thresholds 25/20 mm x per-cell NDJFM model/GPCP 1DD mean-rain ratio (Jul 1997-Jun 2019; "
     "domain ratio 1.22; medians 29.5/23.6 mm), fixed in time", "all P periods"),
    ("TAD05raw_sens", "P", "TAD05 with the original 25 mm / 20 mm", DOM, "Tadross et al. 2005; Moeletsi & Walker "
     "2012", "10.1175/JCLI3423.1; 10.4314/wsa.v38i5.17", "original station thresholds", "all P periods"),
    ("TAD05rel_sens", "P", "TAD05eq with thresholds re-scaled every year by the moving NDJFM mean relative to "
     "1997-2019 (diagnostic: removes the mean-rain change)", DOM, "derived from Tadross et al. 2005",
     "10.1175/JCLI3423.1", "not a literature rule", "all P periods"),
    ("TAD05eq_SAZW_sens", "P", "TAD05eq on Tadross's region", DOM + " restricted to lat <= 15S, 16-33E",
     "Tadross et al. 2005", "10.1175/JCLI3423.1", "domain sensitivity", "all P periods"),
    ("FRAC15_sens", "P", "per cell, 15% / 85% of the 1 Sep - 30 Apr season total (Smith et al. 2008 rule), weighted median",
     DOM, "Smith, Wilson & Suppiah 2008, J Climate 21:4298-4311", "10.1175/2008JCLI2109.1",
     "sensitivity of the percentile family; season 1 Sep - 30 Apr as in the paper", "all P periods"),
    ("LM01land_sens", "P", "LM01 on the land-domain area mean (exist_R1's method, land-only domain)", DOM,
     "Liebmann & Marengo 2001, J Climate 14:4308-4318", "10.1175/1520-0442(2001)014<4308:IVOTRS>2.0.CO;2",
     "domain sensitivity of exist_R1", "all P periods"),
]
FAM = {d[0]: d[1] for d in DEFS}
MAIN = [d[0] for d in DEFS if not d[0].endswith("_sens")]


def exist_tables(src):
    out = []
    r = pd.read_csv(ROOT / f"data_regdef/regdef_annual_{src}.csv"); r = r[r.region == REG].sort_values("year")
    df = enslib.annual_frame(REG, src, "exist_regdef", r.year.values, r.on_cal.values, r.wd_cal.values)
    chk = np.nanmax(abs(df.on_dVE.values - r.on_dVE.values)), np.nanmax(abs(df.wd_dVE.values - r.wd_dVE.values))
    assert max(chk) < 2e-3, chk
    out.append(df)
    u = pd.read_csv(ROOT / f"tab_coherence/regional_annual_{UNI[src]}.csv")
    u = u[(u["mask"] == "primary") & (u.region == REG)].sort_values("year")
    for k in "1234":
        out.append(enslib.annual_frame(REG, src, f"exist_R{k}", u.year.values, u[f"R{k}on"].values + JUL1,
                                       u[f"R{k}wd"].values + JUL1, kind="clim" if k == "3" else "yearly"))
    return out


def annual():
    A = {}
    for src in enslib.SRCS:
        parts = exist_tables(src)
        p = pd.read_csv(HERE / f"pdefs_{src}.csv"); parts.append(p[p.defn != "DUN16chk"])
        df = pd.concat(parts, ignore_index=True)[STD]
        df.to_csv(HERE / f"annual_{src}.csv", index=False, float_format="%.3f")
        A[src] = df
    return pd.concat(A.values(), ignore_index=True)


def deltas(allf):
    d = enslib.deltas(allf)
    d = d[d.defn != "exist_R3"]
    r3 = pd.read_csv(HERE / "r3clim_deltas.csv").drop(columns=["dframe"])
    d = pd.concat([d, r3], ignore_index=True)
    d["family"] = d.defn.map(FAM); d["main"] = d.defn.isin(MAIN)
    d = d.sort_values(["period", "var", "family", "defn"])
    d.to_csv(HERE / "deltas.csv", index=False, float_format="%.4f")
    return d


def consistency(d):
    rows = []
    for per in ("holo", "holo75", "fut585", "fut245", "fut585r", "holo33"):
        for v in ("on_dVE", "wd_dVE", "len"):
            for s in ("P",):
                x = d[(d.period == per) & (d["var"] == v) & d.main]
                if s == "P":
                    x = x[x.family == "P"]
                x = x[np.isfinite(x.delta)]
                n = len(x)
                if n == 0:
                    continue
                pos, neg = int((x.delta > 0).sum()), int((x.delta < 0).sum())
                sig = x.p < 0.05
                rd = x[x.defn == "exist_regdef"]
                rows.append(dict(period=per, var=v, set=s, n=n, n_pos=pos, n_neg=neg,
                                 n_sig_pos=int((sig & (x.delta > 0)).sum()), n_sig_neg=int((sig & (x.delta < 0)).sum()),
                                 frac_major=max(pos, neg) / n, median=x.delta.median(),
                                 iqr=x.delta.quantile(0.75) - x.delta.quantile(0.25),
                                 min=x.delta.min(), max=x.delta.max(),
                                 regdef_delta=rd.delta.iloc[0] if len(rd) else np.nan,
                                 regdef_p=rd.p.iloc[0] if len(rd) else np.nan,
                                 defs=";".join(x.defn)))
    c = pd.DataFrame(rows)
    c.to_csv(HERE / "consistency.csv", index=False, float_format="%.3f")
    return c


def corr(allf):
    names = [d[0] for d in DEFS]
    kinds = allf.groupby("defn").kind.first().to_dict()
    rows = []
    h = allf[allf.src == "holo"]
    f = allf[(allf.src == "fut_ssp585") & (allf.year >= 1953) & (allf.year <= 2099)]
    for v in ("on_dVE", "wd_dVE"):
        H = h.pivot(index="year", columns="defn", values=v).sort_index()
        yrs = H.index.values
        Hres = pd.DataFrame({k: H[k].values - enslib.moving(H[k].values, yrs, "holo") for k in H}, index=yrs)
        cent = np.minimum(yrs // 100 * 100, 9700)
        Hc = H.groupby(cent).mean()
        Fy = f.pivot(index="year", columns="defn", values=v).sort_index()
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for scale, T, ok in (("holo_interannual", Hres, kinds.get(a) == kinds.get(b) == "yearly"),
                                     ("holo_century", Hc, True),
                                     ("ssp585_yearly", Fy, kinds.get(a) == kinds.get(b) == "yearly")):
                    if not ok or a not in T or b not in T:
                        continue
                    m = np.isfinite(T[a].values) & np.isfinite(T[b].values)
                    if m.sum() < 10:
                        continue
                    r = np.corrcoef(T[a].values[m], T[b].values[m])[0, 1]
                    rows.append(dict(defn1=a, defn2=b, var=v, scale=scale, r=r, n=int(m.sum()),
                                     main_pair=(a in MAIN and b in MAIN)))
    c = pd.DataFrame(rows)
    c.to_csv(HERE / "corr.csv", index=False, float_format="%.3f")
    return c


def figure(d):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ka = {"ka80": "8 ka", "ka75": "7.5 ka"}
    pers = [("holo", f"{ka[enslib.PERIODS['holo'][2]]} - 0 ka"),
            ("holo75", f"{ka[enslib.PERIODS['holo75'][2]]} - 0 ka (SI)"),
            ("fut585", "SSP5-8.5 2070-2099 - 0 ka"), ("fut245", "SSP2-4.5 2070-2099 - 0 ka"),
            ("fut585r", "SSP5-8.5 2070-2099 - 1985-2014")]
    vs = [("on_dVE", "onset"), ("wd_dVE", "withdrawal"), ("len", "season length")]
    names = [x[0] for x in DEFS]
    col = {"P": "#2C6FB0"}
    fig, ax = plt.subplots(len(pers), 3, figsize=(11, 2.9 * len(pers)), sharey=True)
    for i, (per, pl) in enumerate(pers):
        for j, (v, vl) in enumerate(vs):
            a = ax[i, j]
            for k, n in enumerate(names):
                x = d[(d.defn == n) & (d.period == per) & (d["var"] == v)]
                if len(x) == 0 or not np.isfinite(x.delta.iloc[0]):
                    continue
                dl, se = x.delta.iloc[0], x.se.iloc[0]
                main = not n.endswith("_sens")
                c = col[FAM[n]]
                a.errorbar(dl, k, xerr=1.96 * se if np.isfinite(se) else None, fmt="o" if main else "D",
                           mfc=c if main else "white", mec=c, ecolor=c, ms=5 if main else 4, capsize=2, lw=1)
                if np.isfinite(x.p.iloc[0]) and x.p.iloc[0] < 0.05:
                    a.text(dl, k - 0.35, "*", color=c, ha="center", va="center", fontsize=9)
            a.axvline(0, color="0.5", lw=0.8)
            a.set_title(f"{vl}: {pl}", fontsize=8.5)
            a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=7.5)
            a.invert_yaxis() if (i == 0 and j == 0) else None
            if i == len(pers) - 1:
                a.set_xlabel("change (days after the vernal equinox)", fontsize=8)
            a.tick_params(axis="x", labelsize=7.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=col["P"], label="P (daily rain)"),
         Line2D([], [], marker="D", ls="", mfc="white", color="0.3", label="sensitivity (not counted)")]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.982))
    fig.suptitle("SAF onset/withdrawal definitions: change +- 1.96 se (* p < 0.05, Welch n_eff)",
                 fontsize=9, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.962))
    fig.savefig(HERE / "ens_SAF.png", dpi=150)


def defs_csv():
    df = pd.DataFrame(DEFS, columns=["defn", "family", "short_desc", "cells", "source", "doi",
                                     "threshold_note", "periods_available"])
    df["counted"] = ~df.defn.str.endswith("_sens")
    df.to_csv(HERE / "defs.csv", index=False)


def main():
    allf = annual()
    defs_csv()
    d = deltas(allf)
    c = consistency(d)
    corr(allf)
    figure(d)
    pd.set_option("display.width", 200)
    print(c.drop(columns=["defs"]).round(2).to_string())


if __name__ == "__main__":
    main()
