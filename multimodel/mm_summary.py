#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OURS = "AWIESM2 (this study)"
R7 = ["NAM", "NAF", "SAS", "EAS", "SAM", "SAF", "AUS"]
R8 = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
IDX = ["b17on", "b17wd", "summer_pr", "sdii", "rx1day", "r95ptot"]
LAB = {"b17on": "onset", "b17wd": "withdrawal", "summer_pr": "summer rain", "sdii": "SDII", "rx1day": "Rx1day",
       "r95ptot": "R95pTOT", "rx5day": "Rx5day"}
out = []


def md(df, floatfmt="{:.1f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                         else ("" if isinstance(v, float) else str(v)) for v in r.values) + " |")
    return "\n".join(lines)


def p(s=""):
    out.append(s)


L = pd.read_csv(HERE / "lv_mm.csv")
L["mm"] = L.model.replace({"AWI-ESM-1-1-LR": "AWI-ESM", "AWI-ESM-1-REcoM": "AWI-ESM"})
mh = L[L.period == "mh"].pivot_table(index="mm", columns="region", values="d_dVE")
mhp = L[L.period == "mh"].pivot_table(index="mm", columns="region", values="p")
mhl = L[L.period == "mh"].pivot_table(index="mm", columns="region", values="d_lamd")
fu = L[L.period == "ssp585"].pivot_table(index="mm", columns="region", values="d_dVE")
fup = L[L.period == "ssp585"].pivot_table(index="mm", columns="region", values="p")
both = mh.index.intersection(fu.index)
o = L[L.model == OURS].pivot_table(index="period", columns="region", values="d_dVE")
ol = L[L.model == OURS].pivot_table(index="period", columns="region", values="d_lamd")
rows = []
for r in R7:
    s8 = np.sign(o.loc["ours_8ka", r])
    rows.append({"region": r, "MH−PI median": mh[r].median(), "min": mh[r].min(), "max": mh[r].max(),
                 "same sign as 8 ka": f"{int((np.sign(mh[r]) == s8).sum())}/{mh[r].notna().sum()}",
                 "p<0.05 same sign": int(((np.sign(mh[r]) == s8) & (mhp[r] < .05)).sum()),
                 "ours 8 ka": o.loc["ours_8ka", r], "ours 6 ka": o.loc["ours_6ka", r],
                 "MH−PI lam median": mhl[r].median(), "ours 8 ka lam": ol.loc["ours_8ka", r],
                 "SSP−PI median": fu[r].median(), "SSP>0": f"{int((fu[r] > 0).sum())}/{fu[r].notna().sum()}",
                 "SSP p<0.05 >0": int(((fu[r] > 0) & (fup[r] < .05)).sum()), "ours SSP": o.loc["ours_ssp585", r],
                 "MH, SSP opposite": f"{int((np.sign(mh.loc[both, r]) != np.sign(fu.loc[both, r])).sum())}/{len(both)}"})
p("## Conclusion 1. Phase of the first harmonic of regional monthly rainfall (Lv et al. 2024), days after the vernal equinox")
p()
p(f"CMIP6/PMIP4: {mh.shape[0]} models with midHolocene, {fu.shape[0]} with ssp585, {len(both)} with both "
  "(AWI-ESM = AWI-ESM-1-1-LR midHolocene with AWI-ESM-1-REcoM ssp585). midHolocene and piControl: the last 100 years. "
  "ssp585 = 2070–2099. 'lam' = converted to solar longitude (days). This model: 8 ka and 6 ka minus 0 ka, SSP5-8.5 2070–2099 minus 0 ka, "
  "land monsoon domain of 0 ka.")
p()
p(md(pd.DataFrame(rows)))
p()

C = pd.read_csv(HERE / "changes.csv")
p("## Conclusion 1 (daily models). B17 onset and withdrawal, days after the vernal equinox")
p()
for per_c, per_o, lab in (("mh", ["8ka", "6ka"], "MH − PI (ours 8 ka, 6 ka − 0 ka)"), ("ssp585", ["ssp585"], "SSP5-8.5 2070–2099 − PI (ours − 0 ka)")):
    for k in ("b17on", "b17wd"):
        x = C[(C["index"] == k) & (C.period.isin([per_c] + per_o))]
        x = x.assign(col=np.where(x.model == OURS, "ours " + x.period, x.model))
        t = x.pivot_table(index="region", columns="col", values="change").reindex(R8)
        sig = x.pivot_table(index="region", columns="col", values="p").reindex(R8)
        t = t.round(1).astype(str) + np.where(sig < .05, "*", "")
        p(f"**{LAB[k]}, {lab}** (* p < 0.05)")
        p()
        p(md(t.reset_index()))
        p()

p("## Agreement of the six daily models with this model's sign (n same sign / n models; in brackets p < 0.05 and same sign)")
p()
p("Holocene: MH − PI against this model's 8 ka − 0 ka; future: SSP5-8.5 2070–2099 − PI against this model's 2070–2099 − 0 ka. "
  "Values after the slash: this model's change. Timing in days after the vernal equinox, rain indices in % (R95pTOT in pp).")
p()
AG = []
for per_c, per_o in (("mh", "8ka"), ("ssp585", "ssp585")):
    rows = []
    for k in IDX:
        row = {"period": per_c, "index": LAB[k]}
        for r in R8:
            o = C[(C.model == OURS) & (C.period == per_o) & (C["index"] == k) & (C.region == r)]
            x = C[(C.model != OURS) & (C.period == per_c) & (C["index"] == k) & (C.region == r)]
            if o.empty or x.empty:
                continue
            sg = np.sign(o.change.iloc[0])
            same = np.sign(x.change) == sg
            row[r] = f"{int(same.sum())}/{len(x)} ({int((same & (x.p < .05)).sum())}) / {o.change.iloc[0]:+.1f}"
            AG.append(dict(period=per_c, index=k, region=r, ours=o.change.iloc[0], ours_p=o.p.iloc[0], n=len(x),
                           n_same=int(same.sum()), n_same_sig=int((same & (x.p < .05)).sum()),
                           median_models=float(x.change.median())))
        rows.append(row)
    p(md(pd.DataFrame(rows)))
    p()
pd.DataFrame(AG).to_csv(HERE / "agreement.csv", index=False, float_format="%.3f")

E = pd.read_csv(HERE / "excess.csv")
m8 = E[E.region == "mean8"]
p("## Conclusion 2. Rx1day change minus summer rainfall change (percentage points of the reference)")
p()
rows = []
for m in m8.model.unique():
    row = {"model": m}
    for per in ("mh", "8ka", "6ka", "ssp585", "ssp585_vs_hist"):
        g = m8[(m8.model == m) & (m8.period == per)]
        if len(g):
            g = g.iloc[0]
            row[per] = f"{g.excess:+.1f} [{g.ci95_lo:+.1f}, {g.ci95_hi:+.1f}] {int(g.n_pos)}/8 >0, {int(g.n_sig_pos)}↑ {int(g.n_sig_neg)}↓"
    rows.append(row)
p("Eight-region mean, 95% t interval across regions, regions with positive excess, regions significant up/down (effective-sample-size t test).")
p()
p(md(pd.DataFrame(rows).fillna("")))
p()
for per in ("mh", "ssp585"):
    x = E[(E.region != "mean8") & (E.period.isin([per] + (["8ka", "6ka"] if per == "mh" else [])))]
    x = x.assign(col=np.where(x.model == OURS, "ours " + x.period, x.model))
    t = x.pivot_table(index="region", columns="col", values="excess").reindex(R8)
    p(f"**Excess by region, {per}**")
    p()
    p(md(t.reset_index()))
    p()

RB = pd.read_csv(HERE / "range_robust.csv")
RG = pd.read_csv(HERE / "range.csv")
SG = pd.read_csv(HERE / "sigma.csv")
p("## Conclusion 3. Future (2070–2099, SSP5-8.5) outside natural variability: number of the eight regions")
p()
p("Range types: 'pi' = 30-year (and 20, 50, sliding 30/10) windows of the last 100 piControl years; 'mhpi' = last 100 years of "
  "midHolocene plus piControl; '_full' = whole runs. Counted only when outside for every window choice. "
  "σ: |change| > 2σ30 and > 2√2σ30, σ30 from the last 100 piControl years (n_eff from lag-1 autocorrelation). "
  "This model: 'ka0' = 0 ka only, 'ka8ka0'/'ka6ka0' = that window plus 0 ka, 'holo' = all Holocene windows (manuscript, without 8.2 ka).")
p()
cnt = RB.groupby(["model", "rtype", "index"]).robust.sum().unstack("index")
sg = SG[SG.period == "ssp585"].groupby(["model", "index"])[["out2", "out2r2"]].sum()
rows = []
for m in RB.model.unique():
    types = ["ka0", "ka8ka0", "ka6ka0", "holo"] if m == OURS else ["pi", "mhpi", "pi_full", "mhpi_full"]
    for rt in types:
        if (m, rt) in cnt.index:
            rows.append({"model": m, "test": rt, **{LAB[k]: int(cnt.loc[(m, rt), k]) for k in IDX if k in cnt.columns}})
    for s, lab in (("out2", "2σ30"), ("out2r2", "2√2σ30")):
        if (m, "rx1day") in sg.index:
            rows.append({"model": m, "test": lab, **{LAB[k]: int(sg.loc[(m, k), s]) for k in IDX if (m, k) in sg.index}})
p(md(pd.DataFrame(rows)))
p()
w = RG[(RG.L == 30) & (RG.step == 30)].assign(width=lambda d: d.hmax - d.hmin)
ww = w.groupby(["model", "rtype"]).agg(nwin=("nwin", "median"), width_rx1day=("width", lambda s: s[w.loc[s.index, "index"] == "rx1day"].median()),
                                         width_summer=("width", lambda s: s[w.loc[s.index, "index"] == "summer_pr"].median())).reset_index()
p("**Range width for 30-year non-overlapping windows** (median over regions; Rx1day and summer rainfall in % of the reference)")
p()
p(md(ww))
p()
sgm = SG[SG.period.isin(["mh", "8ka", "6ka"])].groupby(["model", "period", "index"])[["out2", "out2r2"]].sum().reset_index()
t = sgm.pivot_table(index=["model", "period"], columns="index", values="out2").reset_index()
p("**Holocene side, |change| > 2σ30 (regions of 8)**: MH − PI and ours 8 ka, 6 ka − 0 ka")
p()
p(md(t.rename(columns=LAB)))
p()
MBF = HERE / "mb_regional_cmip.csv"
if MBF.exists():
    M = pd.read_csv(MBF)
    O = pd.read_csv(HERE / "mb_ours.csv").assign(model=OURS)
    T = pd.read_csv(HERE.parents[0] / "tab_mb/mb_regional.csv")
    T = T[(T.season == "main") & (T.period == "fut585")].assign(model=OURS, period="ssp585")
    A = pd.concat([M, O, T], ignore_index=True)
    A["attr"] = A.dTE.abs() < np.maximum(A.dTH.abs(), A.dDY.abs())
    A["dom"] = np.where(~A.attr, "–", np.where(A.dDY.abs() > A.dTH.abs(), "DY", "TH"))
    A.to_csv(HERE / "mb_attrib.csv", index=False, float_format="%.4f")
    p("## Conclusion 4. Moisture budget (summer, mm/day): dominant term where attributable (|dTE| < max(|dTH|, |dDY|))")
    p()
    p("Monthly-mean decomposition (no sub-monthly eddies; dTE is the residual). midHolocene and piControl last 100 years, "
      "ssp585 2070–2099. This model: 8 ka, 6 ka (6.1–5.9 ka) and 2070–2099 minus 0 ka.")
    p()
    rows = []
    for (m, per), g in A[A.period.isin(["mh", "8ka", "6ka", "ssp585"])].groupby(["model", "period"]):
        g = g.set_index("region").reindex(R8)
        rows.append({"model": m, "period": per, "attributable": int(g.attr.sum()), "DY dominant": int((g.dom == "DY").sum()),
                     "TH dominant": int((g.dom == "TH").sum()), "dTH > 0": int((g.dTH > 0).sum()),
                     "mean |dDY|": g.dDY.abs().mean(), "mean |dTH|": g.dTH.abs().mean(),
                     **{r: g.loc[r, "dom"] for r in R8}})
    p(md(pd.DataFrame(rows)))
    p()

Y = pd.read_csv(HERE / "years_used.csv")
p("## Years used")
p()
p(md(Y))
(HERE / "summary.md").write_text("# Multi-model check, tables\n\n" + "\n".join(out) + "\n")
print("summary.md written")
