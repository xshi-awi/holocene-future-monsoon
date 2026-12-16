#!/usr/bin/env python3
import numpy as np, pandas as pd
from sascommon import E, ROOT, HERE

COLS = ["year", "src", "region", "defn", "kind", "on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]
ALL_P = "holo; holo75; fut585; fut245; hist; fut585r; fut245r; holo33"
INDIA = "INDIA = India land 6-30N 68-90E & 0 ka W&D domain, 68 cells (exist_regdef domain)"
RBOX = "primary (0 ka W&D) & SAS box 5-30N 60-105E (half-open)"
D = [
    dict(defn="exist_regdef", family="P", short_desc="Noska & Misra 2016 all-India cumulative anomaly vs moving clim annual mean; onset = day after abs min (not after 30 Sep), demise = max after onset (region-specific definition)",
         domain=INDIA + ", area mean", source="Noska & Misra 2016 GRL", doi="10.1002/2016GL068409",
         threshold_note="no threshold", periods_available=ALL_P),
    dict(defn="M18_sens", family="P", short_desc="Misra et al. 2018 local onset/demise: per cell, local min/max of the yearly cumulative anomaly nearest to AIR date + cell's climatological lag; weighted median. Sensitivity, not a voting member: it is anchored on the yearly exist_regdef (AIR) dates and correlates 0.97-0.99 with them",
         domain=INDIA + ", per cell then median", source="Misra, Bhardwaj & Mishra 2018 Clim Dyn", doi="10.1007/s00382-017-3924-2",
         threshold_note="no threshold; 'nearest extremum' search (q, r widening) implemented as the nearest local extremum to the lagged AIR date", periods_available=ALL_P),
    dict(defn="SA14", family="P", short_desc="Sperber & Annamalai 2014 fractional accumulation 0.2 / 0.8 of the calendar-year total, per cell, weighted median",
         domain=INDIA + ", per cell then median", source="Sperber & Annamalai 2014 Clim Dyn", doi="10.1007/s00382-014-2099-3",
         threshold_note="relative (fractions)", periods_available=ALL_P),
    dict(defn="WL02", family="P", short_desc="Wang & LinHo 2002 RR = R - R_Jan >= 5 mm/day on 12-harmonic pentad climatology (moving window; clim kind), weighted median",
         domain=INDIA + ", per cell then median", source="Wang & LinHo 2002 J Climate (rule as in Zhang & Wang 2008)", doi="10.1175/1520-0442(2002)015<0386:RSOTAP>2.0.CO;2",
         threshold_note="5 mm/day kept: model INDIA JJAS at 0 ka 6.85 mm/day = 0.95 x obs all-India JJAS (~7.2)", periods_available=ALL_P),
    dict(defn="KU06", family="P", short_desc="Kitoh & Uchiyama 2006 NPI = (P-Pmin)/(Pmax-Pmin) > 0.618 on 9-point-smoothed 12-harmonic pentad climatology (clim kind), weighted median",
         domain=INDIA + " (3x3 neighbours for smoothing)", source="Kitoh & Uchiyama 2006 JMSJ", doi="10.2151/jmsj.84.247",
         threshold_note="normalised; no recalibration; nine-point smoother taken as equal-weight 3x3 mean", periods_available=ALL_P),
    dict(defn="AS88", family="P", short_desc="Ananthakrishnan & Soman 1988 Kerala onset: first day from VE-anchored 1 May with P >= T and the 5-day mean from that day >= T; a temporary onset followed by a light spell (>= 10 days < T starting within 15 days) is replaced by the revival date; onset only",
         domain="KERALA = 8.4-12.1N x 75.0-76.9E, 6 T63 cells (4 sea, 2 land), area mean", source="Ananthakrishnan & Soman 1988 J Climatol", doi="10.1002/joc.3370080305",
         threshold_note="T = 10 mm/day x 0.42 = 4.23 mm/day fixed (model 0 ka Kerala JJAS 7.06 / obs ~16.7 mm/day); heavy day + 5-day mean including the onset day; revival date after a temporary onset (IMD convention); 'prolonged' light spell set to 10 days in this study (7 and 15 days tested)", periods_available=ALL_P),
    dict(defn="MR14", family="P", short_desc="Moron & Robertson 2014 agronomic onset: first wet day (>= 1 mm) from VE-anchored 1 Apr starting a 5-day spell >= the local clim mean rainfall of 5-day wet spells (1 Apr-31 Oct), no 10-day spell < 5 mm in the next 30 days; per cell, weighted median; onset only",
         domain=INDIA + ", per cell then median", source="Moron & Robertson 2014 Int J Climatol", doi="10.1002/joc.3745",
         threshold_note="wet-spell threshold relative (moving clim): mean 5-day total of 5-day sequences starting on a wet day in 1 Apr-31 Oct, per cell (paper Fig. 2 caption); 1 mm and 5 mm kept (model/obs JJAS ratio 0.95)", periods_available=ALL_P),
    dict(defn="B17", family="P", short_desc="Bombardi et al. 2017 core version (unified R4 method): local yearly cumulative-anomaly dates from the moving-clim first-harmonic start, weighted median",
         domain=INDIA + " & b17ok (67 cells), per cell then median", source="Bombardi et al. 2017 Front Earth Sci (core version)", doi="10.3389/feart.2017.00014",
         threshold_note="no threshold; B&C09 derivative/persistence step not implemented", periods_available=ALL_P),
    dict(defn="exist_R4_sens", family="P", short_desc="unified R4 = B17 core median on the unified domain (domain sensitivity of B17)",
         domain=RBOX + " & b17ok", source="Bombardi et al. 2017 Front Earth Sci (core version)", doi="10.3389/feart.2017.00014",
         threshold_note="no threshold; B&C09 derivative/persistence step not implemented", periods_available=ALL_P),
    dict(defn="exist_R1_sens", family="P", short_desc="unified R1 = NM16 on the unified domain (domain sensitivity of exist_regdef)",
         domain=RBOX + ", area mean (incl. ocean)", source="Noska & Misra 2016 GRL", doi="10.1002/2016GL068409",
         threshold_note="no threshold", periods_available=ALL_P),
    dict(defn="exist_R2_sens", family="P", short_desc="unified R2 = SA14 0.2/0.8 on the area-mean series (domain/aggregation sensitivity of SA14)",
         domain=RBOX + ", area mean", source="Sperber & Annamalai 2014 Clim Dyn", doi="10.1007/s00382-014-2099-3",
         threshold_note="relative", periods_available=ALL_P),
    dict(defn="exist_R3_sens", family="P", short_desc="unified R3 = ZW08/WL02 RR >= 5 (clim kind) median (domain sensitivity of WL02)",
         domain=RBOX + " & b17ok", source="Zhang & Wang 2008 Int J Climatol", doi="10.1002/joc.1659",
         threshold_note="5 mm/day; window deltas exact (ref_fields; 8 ka from r3_ref_fields), se from cells west of 100E", periods_available=ALL_P),
    dict(defn="AS88_abs_sens", family="P", short_desc="AS88 with the original 10 mm/day (revival rule as AS88)", domain="KERALA", source="Ananthakrishnan & Soman 1988 J Climatol",
         doi="10.1002/joc.3370080305", threshold_note="original absolute 10 mm/day", periods_available=ALL_P),
    dict(defn="AS88_rel_sens", family="P", short_desc="AS88 with T moving with the climatology (10 x moving JJAS clim / 16.7; revival rule as AS88)", domain="KERALA",
         source="Ananthakrishnan & Soman 1988 J Climatol", doi="10.1002/joc.3370080305",
         threshold_note="relative, removes rainfall-amount aliasing", periods_available=ALL_P),
]


def build():
    b17 = pd.read_csv(HERE / "b17_annual.csv")
    ann = {}
    for src in E.SRCS:
        p = pd.read_csv(HERE / f"p_annual_{src}.csv")
        p["defn"] = p.defn.replace({"exist_R4": "exist_R4_sens", "M18": "M18_sens"})
        a = pd.concat([p, b17[b17.src == src]], ignore_index=True)[COLS]
        ann[src] = a
        a.to_csv(HERE / f"annual_{src}.csv", index=False, float_format="%.3f")
    defs = pd.DataFrame(D)
    defs["member"] = np.where(defs.defn.str.endswith("_sens"), "sens", "main")
    defs.to_csv(HERE / "defs.csv", index=False)
    fam = defs.set_index("defn").family
    allann = pd.concat(ann.values(), ignore_index=True)
    dl = E.deltas(allann)
    dl = dl[dl.kind != "clim"]
    cd = pd.read_csv(HERE / "p_clim_deltas.csv")
    dl = pd.concat([dl, cd.drop(columns=["delta_subdomain"])], ignore_index=True)
    dl = dl[np.isfinite(dl.delta)]
    dl.insert(1, "family", dl.defn.map(fam))
    dl.to_csv(HERE / "deltas.csv", index=False, float_format="%.4g")
    return ann, defs, dl


def consistency(dl):
    rows = []
    for st in ("P",):
        for per in ("holo", "holo75", "fut585", "fut245", "fut585r", "holo33"):
            for v in ("on_dVE", "wd_dVE", "len"):
                g = dl[(dl.period == per) & (dl["var"] == v) & ~dl.defn.str.endswith("_sens")]
                if st == "P":
                    g = g[g.family == "P"]
                x = g.delta.values; p = g.p.values
                if len(x) == 0:
                    continue
                npos, nneg = int((x > 0).sum()), int((x < 0).sum())
                rows.append(dict(set=st, period=per, var=v, n=len(x), n_pos=npos, n_neg=nneg,
                                 n_sig_pos=int(((x > 0) & (p < 0.05)).sum()), n_sig_neg=int(((x < 0) & (p < 0.05)).sum()),
                                 sign_frac=max(npos, nneg) / len(x), median=np.median(x),
                                 iqr=np.subtract(*np.percentile(x, [75, 25])), min=x.min(), max=x.max(),
                                 defns=";".join(f"{d}:{y:+.1f}" for d, y in zip(g.defn, x))))
    c = pd.DataFrame(rows); c.to_csv(HERE / "consistency.csv", index=False, float_format="%.3f")
    return c


def corr(ann, defs):
    kind = pd.concat(ann.values()).groupby("defn").kind.first()
    rows = []
    h = ann["holo"]
    piv, dtr = {}, {}
    for v in ("on_dVE", "wd_dVE"):
        P = h.pivot(index="year", columns="defn", values=v)
        piv[v] = P
        T = P.copy()
        for c in P.columns:
            s = P[c].dropna()
            if len(s) > 3:
                T.loc[s.index, c] = s.values - E.moving(s.values, s.index.values, "holo")
        dtr[v] = T
    f = ann["fut_ssp585"]; f = f[(f.year >= 1953) & (f.year <= 2099)]
    for v in ("on_dVE", "wd_dVE"):
        F = f.pivot(index="year", columns="defn", values=v)
        Fd = F.copy()
        for c in F.columns:
            s = F[c].dropna()
            if len(s) > 3:
                Fd.loc[s.index, c] = s.values - E.moving(s.values, s.index.values, "fut_ssp585")
        cent = piv[v].copy(); cent["c"] = np.minimum(cent.index // 100 * 100, 9700)
        cnt = cent.groupby("c").count(); C = cent.groupby("c").mean().where(cnt >= 50)
        names = sorted(set(piv[v].columns) | set(F.columns))
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for scale, M, yearly_only in (("holo_interannual", dtr[v], True), ("holo_centennial", C, False),
                                               ("ssp585_yearly", F, True), ("ssp585_interannual", Fd, True)):
                    if a not in M or b not in M:
                        continue
                    if yearly_only and (kind.get(a) == "clim" or kind.get(b) == "clim"):
                        continue
                    m = M[[a, b]].dropna()
                    if len(m) < 10 or m[a].std() == 0 or m[b].std() == 0:
                        continue
                    rows.append(dict(defn1=a, defn2=b, var=v.split("_")[0], scale=scale, n=len(m),
                                     r=float(np.corrcoef(m[a], m[b])[0, 1])))
    c = pd.DataFrame(rows); c.to_csv(HERE / "corr.csv", index=False, float_format="%.3f")
    return c


def plot(dl, defs):
    import sys
    sys.path.insert(0, str(ROOT / "data_unified"))
    import figstyle
    import matplotlib.pyplot as plt
    rank = {"P": 0}
    dd = defs.assign(fr=defs.family.map(rank), mr=(defs.member != "main").astype(int))
    order = list(dd.sort_values(["fr", "mr"], kind="stable").defn)
    order = [d for d in order if d in set(dl.defn)]
    col = {"P": "#1b6ca8"}
    pers = [("holo", "8 ka\n- 0 ka"), ("holo75", "7.5 ka - 0 ka\n(SI)"), ("fut585", "SSP5-8.5 2070-99\n- 0 ka"),
            ("fut245", "SSP2-4.5 2070-99\n- 0 ka"), ("fut585r", "SSP5-8.5 2070-99\n- 1985-2014"),
            ("holo33", "6.2-5.2 ka - 1.3-0.1 ka\ndecades")]
    vs = [("on_dVE", "onset"), ("wd_dVE", "withdrawal"), ("len", "length")]
    fig, ax = plt.subplots(3, len(pers), figsize=(183 / 25.4, 150 / 25.4), sharey=True)
    y = {d: i for i, d in enumerate(order[::-1])}
    fam = defs.set_index("defn").family; mem = defs.set_index("defn").member
    for i, (v, vn) in enumerate(vs):
        for j, (per, pn) in enumerate(pers):
            a = ax[i, j]; g = dl[(dl.period == per) & (dl["var"] == v)]
            a.axvline(0, color="0.6", lw=0.5)
            for _, r in g.iterrows():
                c = col[fam[r.defn]]; yy = y[r.defn]
                a.errorbar(r.delta, yy, xerr=1.96 * r.se if np.isfinite(r.se) else None, fmt="o", ms=2.6,
                           color=c, mfc=c if mem[r.defn] == "main" else "white", lw=0.7, capsize=0)
            if i == 0:
                a.set_title(pn, fontsize=6)
            if j == 0:
                a.set_ylabel(vn)
            if i == 2:
                a.set_xlabel("change (days)")
    ax[0, 0].set_yticks(range(len(order))); ax[0, 0].set_yticklabels(order[::-1])
    for a in ax.flat:
        a.tick_params(axis="y", labelsize=5)
        for k in range(1, len(order)):
            if fam[order[::-1][k]] != fam[order[::-1][k - 1]]:
                a.axhline(k - 0.5, color="0.85", lw=0.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=col[k], label=k) for k in col]
    handles.append(plt.Line2D([], [], marker="o", ls="", color="k", mfc="white", label="_sens"))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("SAS onset/withdrawal ensemble: change in days after the vernal equinox (+/- 1.96 se)",
                 y=1.03, fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "ens_SAS.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ann, defs, dl = build()
    c = consistency(dl)
    r = corr(ann, defs)
    plot(dl, defs)
    pd.set_option("display.width", 250)
    print(c.drop(columns="defns").round(1).to_string())
