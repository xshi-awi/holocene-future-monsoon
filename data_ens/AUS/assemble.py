#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import enslib as E

REG = "AUS"
FAM = {"P": ["exist_regdef", "exist_R1_sens", "exist_R2", "exist_R3", "exist_R4", "SWS08", "SWS08_amean_sens",
             "LO07eq", "LO07_50mm_sens"]}
FAMILY = {d: f for f, ds in FAM.items() for d in ds}
ORDER = FAM["P"]

H = "Holocene 8.3 ka-1950 and 1951-2100 (all years)"
DEFS = [
    ("exist_regdef", "P", "LM01 cumulative anomaly (area mean, from 1 Jul, reference = moving-climatology annual mean, onset = day after the minimum, not in the last 91 days of the frame, withdrawal = the following maximum); method and box as in Uehling & Misra 2020",
     "NAUS: north Australian land 20-10S 120-150E & 0 ka W&D domain, 35 cells, area mean", "Liebmann & Marengo 2001 J Clim (box and method as in Uehling & Misra 2020 J Clim 33)",
     "10.1175/1520-0442(2001)014<4308:IVOTRS>2.0.CO;2; 10.1175/JCLI-D-19-0592.1", "no threshold", H),
    ("exist_R1_sens", "P", "unified R1 = the same LM01 method on the unified domain (sensitivity, not voted)", "UNI: 0 ka W&D domain & 20S-0 100-160E, 232 cells (incl. Indonesia, southern New Guinea and ocean)",
     "Noska & Misra 2016 GRL / LM01", "10.1002/2016GL068409", "no threshold", H),
    ("exist_R2", "P", "unified R2: day the Jul-Jun frame cumulative rainfall reaches 20% / 80% (fractional accumulation)", "UNI area mean",
     "Sperber & Annamalai 2014 Clim Dyn 43", "10.1007/s00382-014-2099-3", "relative threshold 20%/80%", H),
    ("exist_R3", "P", "unified R3: local 12-harmonic pentad rainfall RR = R - R_Jul >= 5 mm/day (climatological definition, yearly value = 101/31-year moving window), area-weighted median",
     "UNI & b17ok, 219 cells", "Zhang & Wang 2008 IJC 28 (following Wang & LinHo 2002)", "10.1002/joc.1659",
     "absolute threshold 5 mm/day, not recalibrated; dates carry the 1-day offset of the unified pentad-centre convention, differences unaffected", H),
    ("exist_R4", "P", "unified R4: area-weighted median of B17 core-version local yearly dates (harmonic start + LM01 extremes)", "UNI & b17ok, 219 cells",
     "Bombardi et al. 2017 Front Earth Sci 5", "10.3389/feart.2017.00014", "no threshold; core version: only the harmonic start and the LM01 extremes are implemented, not the B&C09 smoothing and persistence criteria", H),
    ("SWS08", "P", "per cell, wet season 1 Sep-30 Apr, onset / end = accumulation reaching 15% / 85% of the season total; area-weighted median",
     "NAUS 35 cells", "Smith, Wilson & Suppiah 2008 J Clim 21", "10.1175/2008JCLI2109.1",
     "relative threshold, no recalibration needed; season 1 Sep-30 Apr as in the paper", H),
    ("SWS08_amean_sens", "P", "SWS08 applied to the NAUS area-mean series (sensitivity)", "NAUS area mean", "Smith et al. 2008", "10.1175/2008JCLI2109.1", "as SWS08", H),
    ("LO07eq", "P", "per cell, first day from 1 Sep on which accumulated rainfall reaches the threshold (BoM operational definition of north Australian wet-season onset); model-equivalent threshold = 50 mm x the cell's 0 ka annual mean / GPCC 1901-1950 annual mean; cells that never reach it enter the median as +inf; onset only",
     "NAUS 35 cells, area-weighted median", "Lo, Wheeler, Meinke & Donald 2007 MWR 135", "10.1175/MWR3473.1",
     "equivalent threshold 18.6-70.9 mm (median 46.3), NAUS area-mean model/obs = 0.82; fixed at 0 ka, constant in time (as in the paper, rainfall-amount changes leak into the timing)", H),
    ("LO07_50mm_sens", "P", "LO07 with the original 50 mm threshold (sensitivity)", "NAUS 35 cells", "Lo et al. 2007", "10.1175/MWR3473.1", "original threshold 50 mm", H),
]


def load_annual():
    out = {}
    for src in E.SRCS:
        df = pd.read_csv(HERE / f"P_annual_{src}.csv")
        df = df[df.defn.isin(ORDER)]
        out[src] = df
    return out


def deltas_all(ann):
    df = pd.concat(ann.values(), ignore_index=True)
    D = E.deltas(df)
    cl = pd.read_csv(HERE / "P_clim_deltas.csv")
    D = pd.concat([D[D.defn != "exist_R3"], cl], ignore_index=True)
    D["family"] = D.defn.map(FAMILY); D["sens"] = D.defn.str.endswith("_sens")
    D["o"] = D.defn.map({d: i for i, d in enumerate(ORDER)})
    return D.sort_values(["o", "period", "var"]).drop(columns="o")


def consistency(D):
    rows = []
    for st, fams in (("P", ["P"]),):
        for per in ("holo", "holo75", "fut585", "fut245", "fut585r", "fut245r", "holo33"):
            for v in ("on_dVE", "wd_dVE", "len"):
                x = D[(D.period == per) & (D["var"] == v) & D.family.isin(fams) & ~D.sens & np.isfinite(D.delta)]
                n = len(x)
                if n == 0:
                    continue
                d = x.delta.values; p = x.p.values; npos, nneg = (d > 0).sum(), (d < 0).sum()
                rows.append(dict(set=st, period=per, var=v, n=n, n_pos=npos, n_neg=nneg,
                                 n_sig_pos=((d > 0) & (p < 0.05)).sum(), n_sig_neg=((d < 0) & (p < 0.05)).sum(),
                                 n_untested=int(np.isnan(p).sum()), sign_agree=max(npos, nneg) / n,
                                 median=np.median(d), iqr=np.subtract(*np.percentile(d, [75, 25])),
                                 min=d.min(), max=d.max(), members=";".join(x.defn)))
    return pd.DataFrame(rows)


def century(df):
    y = df.year.values.copy(); c = (y // 100) * 100; c[y == 9800] = 9700
    return c


def corr(ann):
    rows = []
    h = ann["holo"]; f = ann["fut_ssp585"]
    for v in ("on_dVE", "wd_dVE"):
        P = h.pivot(index="year", columns="defn", values=v); yrs = P.index.values
        kinds = h.groupby("defn").kind.first()
        A = pd.DataFrame(P.values - E.moving(P.values, yrs, "holo"), index=yrs, columns=P.columns)
        cc = century(pd.DataFrame({"year": yrs}))
        Cm = P.groupby(cc).mean(); Cn = P.groupby(cc).count(); Cm[Cn < 50] = np.nan
        F = f[(f.year >= 1953) & (f.year <= 2099)].pivot(index="year", columns="defn", values=v)
        fy = F.index.values
        FA = pd.DataFrame(F.values - E.moving(F.values, fy, "fut_ssp585"), index=fy, columns=F.columns)
        names = [d for d in ORDER if d in set(P.columns) | set(F.columns)]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                r = dict(var=v, defn_a=a, defn_b=b, fam_a=FAMILY[a], fam_b=FAMILY[b])
                clim = kinds.get(a) == "clim" or kinds.get(b) == "clim"
                for key, X in (("holo_iav", A), ("holo_cent", Cm), ("ssp585_yr", F), ("ssp585_iav", FA)):
                    if (clim and key != "holo_cent") or a not in X or b not in X:
                        r[f"r_{key}"], r[f"n_{key}"] = np.nan, 0; continue
                    ok = X[a].notna() & X[b].notna()
                    r[f"n_{key}"] = int(ok.sum())
                    r[f"r_{key}"] = np.corrcoef(X[a][ok], X[b][ok])[0, 1] if ok.sum() > 5 else np.nan
                rows.append(r)
    return pd.DataFrame(rows)


def figure(D):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"P": "#2a78d6"}
    def holo_lab(per):
        _, a, b = E.WIN[E.PERIODS[per][2]]
        return "%g ka − 0 ka" % (round((9800 - (a + b) / 2) / 500) / 2)
    pers = [("holo", holo_lab("holo")), ("holo75", holo_lab("holo75") + ", SI"),
            ("fut585", "SSP5-8.5 2070–99 − 0 ka"), ("fut245", "SSP2-4.5 2070–99 − 0 ka"),
            ("fut585r", "SSP5-8.5 2070–99 − 1985–2014"), ("holo33", "6.2–5.2 ka − 1.3–0.1 ka (33 dec.)")]
    vs = [("on_dVE", "onset"), ("wd_dVE", "withdrawal"), ("len", "season length")]
    names = [d for d in ORDER if d in set(D.defn)]
    fig, ax = plt.subplots(3, len(pers), figsize=(3.4 * len(pers), 10), sharey=True)
    for j, (per, pt) in enumerate(pers):
        for i, (v, vt) in enumerate(vs):
            a = ax[i, j]; a.axvline(0, color="#999", lw=0.8)
            for k, d in enumerate(names):
                x = D[(D.defn == d) & (D.period == per) & (D["var"] == v)]
                if x.empty or not np.isfinite(x.delta.iloc[0]):
                    continue
                dd, se, p = x.delta.iloc[0], x.se.iloc[0], x.p.iloc[0]
                c = col[FAMILY[d]]; sens = d.endswith("_sens")
                if np.isfinite(se):
                    a.plot([dd - 1.96 * se, dd + 1.96 * se], [k, k], color=c, lw=1.6, alpha=0.6 if sens else 1)
                a.plot(dd, k, "o", ms=7, mfc="white" if sens else c, mec=c, mew=1.6)
                if np.isfinite(p) and p < 0.05:
                    a.plot(dd, k, "o", ms=2.5, color="white" if not sens else c)
            a.grid(axis="x", color="#ddd", lw=0.5)
            if i == 0:
                a.set_title(pt, fontsize=10)
            if j == 0:
                a.set_ylabel(vt)
            if i == 2:
                a.set_xlabel("days")
    ax[0, 0].set_yticks(range(len(names))); ax[0, 0].set_yticklabels(names, fontsize=8); ax[0, 0].invert_yaxis()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="-", color=col[f], mfc=col[f], label="P (rain only)") for f in "P"]
    h += [Line2D([], [], marker="o", ls="", color="#555", mfc="white", label="_sens (not voted)"),
          Line2D([], [], marker="o", ls="", color="#555", mfc="#555", label="p < 0.05: dot in marker centre")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("AUS onset / withdrawal ensemble: window differences ± 1.96 se (days after VE)", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(HERE / "ens_AUS.png", dpi=130)


if __name__ == "__main__":
    ann = load_annual()
    for src, df in ann.items():
        df = df.copy(); df["o"] = df.defn.map({d: i for i, d in enumerate(ORDER)})
        df.sort_values(["o", "year"]).drop(columns="o").to_csv(HERE / f"annual_{src}.csv", index=False, float_format="%.3f")
    defs = pd.DataFrame(DEFS, columns=["defn", "family", "short_desc", "domain", "source", "doi",
                                       "threshold_note", "periods_available"])
    defs["in_consensus"] = ~defs.defn.str.endswith("_sens")
    present = set(pd.concat(ann.values()).defn)
    defs["computed"] = defs.defn.isin(present)
    defs.to_csv(HERE / "defs.csv", index=False)
    D = deltas_all(ann); D.to_csv(HERE / "deltas.csv", index=False, float_format="%.4f")
    C = consistency(D); C.to_csv(HERE / "consistency.csv", index=False, float_format="%.3f")
    R = corr(ann); R.to_csv(HERE / "corr.csv", index=False, float_format="%.3f")
    figure(D)
    pd.set_option("display.width", 250)
    print(C.drop(columns="members").round(2).to_string())
