#!/usr/bin/env python3
import pickle
import numpy as np, pandas as pd
import eas_lib as L
E = L.E
ROOT = L.ROOT; OUT = L.HERE
TAG = {"holo": "holo", "fut_ssp585": "ssp585", "fut_ssp245": "ssp245"}
STD = ["year", "src", "region", "defn", "kind", "on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]

DEFS = [
    ("exist_regdef", "P", "Wang & LinHo RR = pentad R - R_Jan >= 5 mm/day on the 12-harmonic moving-window climatology; area-weighted median of cell dates (region-specific definition, data_regdef)",
     "regdef: East Asian land 20-45N 105-140E & 0 ka W&D primary, 99 cells", "Wang & LinHo 2002 J Climate 15:386-398; rule as in Zhang & Wang 2008 IJC 28:1563-1578",
     "10.1175/1520-0442(2002)015<0386:RSOTAP>2.0.CO;2", "absolute 5 mm/day on R - R_Jan (semi-relative); kept as in the original (model RR peaks well above 5 mm/day on the domain)"),
    ("KU06", "P", "Kitoh & Uchiyama model-adapted index: 9-point smoothed pentad climatology, annual mean + 12 harmonics, NPI = (P-Pmin)/(Pmax-Pmin); onset first pentad NPI > 0.618, withdrawal first pentad after onset NPI < 0.618; cells with Pmax in Mar-Sep; area-weighted median",
     "regdef 99 cells (smoothing uses the 3x3 neighbours on the wide box)", "Kitoh & Uchiyama 2006 JMSJ 84:247-258", "10.2151/jmsj.84.247",
     "relative (0.618 of each cell's annual range): no recalibration; nine-point smoother with weights p=0.5, q=0.25 (NCL smth9) set in this study"),
    ("KU06jp_sens", "P", "KU06 on the area-mean pentad climatology of their Japan box (their Fig. 3b example)",
     "25-35N 120-140E all cells (land+ocean)", "Kitoh & Uchiyama 2006 JMSJ 84:247-258", "10.2151/jmsj.84.247", "relative, as KU06"),
    ("Kong17", "P", "Kong et al. SOM stages: land daily climatology x sqrt(cos lat), 7-day running mean, 1 Apr-30 Sep, 1-D SOM K=5 (Epanechnikov, batch) trained on 0 ka; every moving-window climatology matched to the 0 ka nodes; onset = first day of a >=10-day run in the mei-yu stage or later, withdrawal = first >=10-day run of the end stage",
     "kong: all land 20-45N 110-140E, 93 cells", "Kong, Swenson & Chiang 2017 J Climate 30:3343-3365", "10.1175/JCLI-D-16-0087.1",
     "no threshold; SOM topology (1x5 chain), init (PC1), radius schedule and the 10-day persistence set in this study"),
    ("Kong17pre_sens", "P", "Kong17 with onset = pre-mei-yu stage (stage >= 2)", "kong 93 cells", "Kong, Swenson & Chiang 2017 J Climate 30:3343-3365",
     "10.1175/JCLI-D-16-0087.1", "as Kong17"),
    ("Kong17yr_sens", "P", "Kong17 nodes applied to each year's own 7-day smoothed daily field (yearly extension, diagnostic for interannual links; same 10-day persistence)",
     "kong 93 cells", "Kong, Swenson & Chiang 2017 J Climate 30:3343-3365 (yearly use in this study)", "10.1175/JCLI-D-16-0087.1", "as Kong17"),
    ("exist_R1", "P", "unified R1: area-mean cumulative anomaly from 1 Jan against the moving annual mean; onset day after the minimum (not in the last 91 days), withdrawal its maximum after onset",
     "primary & EAS sector 20-45N 105-140E (land+ocean), area mean", "Liebmann & Marengo 2001 J Climate 14:4308-4318 / Noska & Misra 2016 GRL 43:4547-4554",
     "10.1175/1520-0442(2001)014<4308:IVOTRS>2.0.CO;2", "no threshold; spring rain puts the minimum in Feb-Mar"),
    ("LM01_land_sens", "P", "exist_R1 recipe on the regdef land area mean", "regdef 99 cells, area mean", "Liebmann & Marengo 2001 J Climate 14:4308-4318",
     "10.1175/1520-0442(2001)014<4308:IVOTRS>2.0.CO;2", "no threshold"),
    ("exist_R2", "P", "unified R2: cumulative fraction of the calendar-year total reaches 0.2 / 0.8 (daily)", "primary & EAS sector, area mean",
     "Sperber & Annamalai 2014 Clim Dyn 43:3219-3244 (method; their six domains do not include East Asia)", "10.1007/s00382-014-2099-3",
     "relative fractions; EAS not in the original domains"),
    ("SA14_land_sens", "P", "exist_R2 recipe on the regdef land area mean", "regdef 99 cells, area mean", "Sperber & Annamalai 2014 Clim Dyn 43:3219-3244",
     "10.1007/s00382-014-2099-3", "relative"),
    ("exist_R3_sens", "P", "unified R3 = Zhang & Wang 2008 RR (same method as exist_regdef) on another domain; non-voting",
     "primary & EAS sector & b17ok (land+ocean), median", "Zhang & Wang 2008 IJC 28:1563-1578", "10.1002/joc.1659", "as exist_regdef"),
    ("exist_R4", "P", "unified R4: Bombardi et al. 2017 core per-year local dates (cumulative anomaly with harmonic search windows), area-weighted median",
     "primary & EAS sector & b17ok, median", "Bombardi et al. 2017 Front Earth Sci 5:14", "10.3389/feart.2017.00014", "no threshold"),
]
FAM = {d[0]: d[1] for d in DEFS}
CLIM = ("exist_regdef", "KU06", "KU06jp_sens", "Kong17", "Kong17pre_sens", "exist_R3_sens")
vote = lambda d: not d.endswith("_sens")


def load_annual(src):
    p = pd.read_csv(OUT / f"p_{src}.csv")
    rd = pd.read_csv(ROOT / f"data_regdef/regdef_annual_{src}.csv"); rd = rd[rd.region == "EAS"]
    years = np.load(E.HERE / f"years_{src}.npy")
    rs = rd.set_index("year").reindex(years)
    mine = p[p.defn == "exist_regdef"].set_index("year").reindex(years)
    m = np.isfinite(rs.on_cal.values) & np.isfinite(mine.on_cal.values)
    ndiff = int((np.abs(rs.on_cal.values[m] - mine.on_cal.values[m]) > 1e-6).sum()
                + (np.abs(rs.wd_cal.values[m] - mine.wd_cal.values[m]) > 1e-6).sum())
    print(f"{src}: exist_regdef recomputation vs data_regdef: {ndiff} differing on/wd values of {2 * m.sum()}")
    p = p[p.defn != "exist_regdef"]
    reg = E.annual_frame(L.REG, src, "exist_regdef", years, rs.on_cal.values, rs.wd_cal.values, kind="clim")
    ra = pd.read_csv(ROOT / f"tab_coherence/regional_annual_{TAG[src]}.csv")
    ra = ra[(ra["mask"] == "primary") & (ra.region == "EAS")].set_index("year").reindex(years)
    ex = [E.annual_frame(L.REG, src, f"exist_R{k}" + ("_sens" if k == 3 else ""), years, ra[f"R{k}on"].values,
                         ra[f"R{k}wd"].values, kind="clim" if k == 3 else "yearly") for k in (1, 2, 3, 4)]
    parts = [reg, p] + ex
    df = pd.concat(parts, ignore_index=True)[STD]
    df["family"] = df.defn.map(FAM)
    return df


def clim_deltas(D, allann):
    win = {}
    for s in E.SRCS:
        with open(OUT / f"pwin_{s}.pkl", "rb") as f:
            win.update({(d, w, s): v for (d, w), v in pickle.load(f).items()})
    for d in CLIM:
        for per, (wa, sa, wb, sb) in L.PERIOD_WINS.items():
            A, B = win.get((d, wa, sa)), win.get((d, wb, sb))
            if A is None or B is None:
                raise RuntimeError(f"pwin missing for {d} {per}: rerun p_defs.py --wins <src>")
            res = L.clim_test(A, B)
            for col, r in res.items():
                m = (D.defn == d) & (D.period == per) & (D["var"] == col)
                if m.sum() != 1:
                    raise RuntimeError((d, per, col, m.sum()))
                D.loc[m, "delta_ymean"] = D.loc[m, "delta"].values
                for k in ("delta", "se", "p", "neff_ref", "neff_new", "mean_ref", "mean_new"):
                    D.loc[m, k] = r[k]
    return D


def consistency(D):
    rows = []
    for st in ("P",):
        for per in ("holo", "holo75", "fut585", "fut245", "fut585r", "holo33"):
            for v in ("on_dVE", "wd_dVE", "len"):
                g = D[(D.period == per) & (D["var"] == v) & D.vote & np.isfinite(D.delta)]
                if st == "P":
                    g = g[g.family == "P"]
                n = len(g)
                if n == 0:
                    continue
                x = g.delta.values; sig = g.p.values < 0.05
                npos, nneg = int((x > 0).sum()), int((x < 0).sum())
                rows.append(dict(set=st, period=per, var=v, n=n, n_pos=npos, n_neg=nneg,
                                 n_sig_pos=int(((x > 0) & sig).sum()), n_sig_neg=int(((x < 0) & sig).sum()),
                                 agree=max(npos, nneg) / n, median=np.median(x),
                                 iqr=np.subtract(*np.percentile(x, [75, 25])), min=x.min(), max=x.max(),
                                 defs=";".join(f"{a}:{b:+.1f}" for a, b in zip(g.defn, x))))
    return pd.DataFrame(rows)


def corr(allann):
    H = allann["holo"]; F = allann["fut_ssp585"]
    kinds = H.groupby("defn").kind.first()
    defs = sorted(set(H.defn) | set(F.defn), key=lambda d: [x[0] for x in DEFS].index(d))
    rows = []
    for v in ("on_dVE", "wd_dVE"):
        piv = H.pivot(index="year", columns="defn", values=v)
        yrs = piv.index.values
        det = {}
        for d in piv.columns:
            x = piv[d].values.astype(float)
            if np.isfinite(x).sum() > 30:
                det[d] = x - E.moving(x, yrs, "holo")
        cyear = np.where(yrs == 9800, 9700, yrs // 100 * 100)
        cen = piv.groupby(cyear).mean()
        pf = F[(F.year >= 1953) & (F.year <= 2099)].pivot(index="year", columns="defn", values=v)
        for i, a in enumerate(defs):
            for b in defs[i + 1:]:
                ka = kinds.get(a, "yearly"); kb = kinds.get(b, "yearly")
                both_yearly = ka == "yearly" and kb == "yearly"
                for scale in ("holo_yearly_detr101", "holo_century", "ssp585_yearly"):
                    if scale != "holo_century" and not both_yearly:
                        continue
                    if scale == "holo_yearly_detr101":
                        if a not in det or b not in det:
                            continue
                        x, y = det[a], det[b]
                    elif scale == "holo_century":
                        if a not in cen or b not in cen:
                            continue
                        x, y = cen[a].values, cen[b].values
                    else:
                        if a not in pf or b not in pf:
                            continue
                        x, y = pf[a].values, pf[b].values
                    ok = np.isfinite(x) & np.isfinite(y)
                    if ok.sum() < 8 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
                        continue
                    rows.append(dict(var=v, scale=scale, defA=a, defB=b, famA=FAM[a], famB=FAM[b],
                                     r=float(np.corrcoef(x[ok], y[ok])[0, 1]), n=int(ok.sum())))
    return pd.DataFrame(rows)


def figure(D):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"P": "#2a78d6"}
    defs = [d[0] for d in DEFS]
    pers = [("holo", "8 ka − 0 ka (main)"), ("holo75", "7.5 ka − 0 ka (SI)"), ("fut585", "SSP5-8.5 2070–99 − 0 ka"),
            ("fut245", "SSP2-4.5 2070–99 − 0 ka"), ("fut585r", "SSP5-8.5 2070–99 − 1985–2014"),
            ("holo33", "6.2–5.2 ka − 1.3–0.1 ka (33 decades)")]
    vars_ = [("on_dVE", "onset"), ("wd_dVE", "withdrawal"), ("len", "season length")]
    fig, axs = plt.subplots(3, len(pers), figsize=(3.8 * len(pers), 13), sharey=True, facecolor="#fcfcfb")
    y = np.arange(len(defs))[::-1]
    for i, (v, vn) in enumerate(vars_):
        for j, (per, pn) in enumerate(pers):
            ax = axs[i, j]; ax.set_facecolor("#fcfcfb")
            ax.axvline(0, color="#8a8984", lw=0.8)
            for k, d in enumerate(defs):
                r = D[(D.defn == d) & (D.period == per) & (D["var"] == v)]
                if r.empty or not np.isfinite(r.delta.iloc[0]):
                    continue
                x, se, p = r.delta.iloc[0], r.se.iloc[0], r.p.iloc[0]
                c = col[FAM[d]]; filled = vote(d)
                if np.isfinite(se):
                    ax.plot([x - 1.96 * se, x + 1.96 * se], [y[k]] * 2, color=c, lw=2, alpha=1 if filled else 0.5,
                            solid_capstyle="round")
                ax.plot(x, y[k], "o", ms=8 if p < 0.05 else 6, mfc=c if filled else "#fcfcfb", mec=c, mew=1.5)
            ax.grid(axis="x", color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(pn, fontsize=10)
            if j == 0:
                ax.set_ylabel(vn, fontsize=11)
            if i == 2:
                ax.set_xlabel("change (days, VE-relative)", fontsize=9)
    axs[0, 0].set_yticks(y)
    for i in range(3):
        axs[i, 0].set_yticklabels(defs, fontsize=8)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=col[f], marker="o", lw=2, label=n) for f, n in (("P", "P rainfall"),)]
    h += [Line2D([], [], color="#52514e", marker="o", mfc="#fcfcfb", lw=0, label="_sens (non-voting)"),
          Line2D([], [], color="#52514e", marker="o", ms=8, lw=0, label="large dot: p < 0.05")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("EAS onset/withdrawal ensemble: window changes ± 1.96 se",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(OUT / "ens_EAS.png", dpi=130, facecolor="#fcfcfb")


def main():
    allann = {s: load_annual(s) for s in E.SRCS}
    for s, df in allann.items():
        df.to_csv(OUT / f"annual_{s}.csv", index=False, float_format="%.3f")
    cat = pd.concat(allann.values(), ignore_index=True)
    D = E.deltas(cat)
    D["delta_ymean"] = np.nan
    D = clim_deltas(D, allann)
    D = D[np.isfinite(D.delta)].reset_index(drop=True)
    D["family"] = D.defn.map(FAM); D["vote"] = D.defn.map(vote)
    D.to_csv(OUT / "deltas.csv", index=False, float_format="%.4f")
    per_av = D.groupby("defn").period.apply(lambda s: ";".join(sorted(set(s))))
    dd = pd.DataFrame(DEFS, columns=["defn", "family", "short_desc", "domain", "source", "doi", "threshold_note"])
    dd["kind"] = dd.defn.map(cat.groupby("defn").kind.first())
    dd["vote"] = dd.defn.map(vote)
    dd["periods_available"] = dd.defn.map(per_av)
    dd.to_csv(OUT / "defs.csv", index=False)
    consistency(D).to_csv(OUT / "consistency.csv", index=False, float_format="%.3f")
    corr(allann).to_csv(OUT / "corr.csv", index=False, float_format="%.3f")
    figure(D)
    print("\nmean dates (dVE) and share of positive season length:")
    for s, df in allann.items():
        g = df.groupby("defn")
        print(s, "\n", pd.concat([g[["on_dVE", "wd_dVE", "len"]].mean().round(1),
                                  g["len"].apply(lambda x: np.mean(x.dropna() > 0) if x.notna().any() else np.nan).rename("len>0")],
                                 axis=1).to_string())
    if not (ROOT / "tab_coherence/regdef_deltas.csv").exists():
        return
    rd = pd.read_csv(ROOT / "tab_coherence/regdef_deltas.csv"); rd = rd[rd.region == "EAS"]
    print("\nexist_regdef vs tab_coherence/regdef_deltas.csv (delta, se, p; its 'holocene' is still 7.5 ka -> holo75):")
    for per_r, per in (("holocene", "holo75"), ("hist", "hist"), ("ssp585", "fut585"), ("ssp245", "fut245")):
        r = rd[rd.period == per_r].iloc[0]
        for v, c in (("on_dVE", "on_dVE"), ("wd_dVE", "wd_dVE"), ("len", "len_dVE")):
            m = D[(D.defn == "exist_regdef") & (D.period == per) & (D["var"] == v)].iloc[0]
            print(f"  {per:7s} {v:7s} mine {m.delta:7.3f} {m.se:6.3f} {m.p:6.3f} | regdef {r[c]:7.3f} {r[c + '_se']:6.3f} {r[c + '_p']:6.3f}")


if __name__ == "__main__":
    main()
