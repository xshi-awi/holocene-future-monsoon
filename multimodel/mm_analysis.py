#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
for p in ("data_unified", "data_regdef", "multimodel"):
    sys.path.insert(0, str(ROOT / p))
import orbit
from sigtest import welch_neff, lag1
from lv_mm import lamd, ORB

REG = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
SHR = {"SAM", "SAF", "AUS"}
IDX = {"summer_pr": "pct", "sdii": "pct", "rx1day": "pct", "rx5day": "pct", "r95ptot": "abs", "b17on": "days", "b17wd": "days"}
CONFIGS = [(30, 30), (20, 20), (50, 50), (30, 10)]
OURS = "AWIESM2 (this study)"
CMIP = ["MPI-ESM1-2-LR", "IPSL-CM6A-LR", "CESM2", "MRI-ESM2-0", "INM-CM4-8", "AWI-ESM"]
VE = 79.5
EV82 = (1608, 1682)


def load(key, exp):
    fs = sorted((HERE / "out").glob(f"rows_{key}_{exp}_*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def to_dve(df, ve):
    df = df.copy()
    off = np.where(df.region.isin(SHR), 181.0, 0.0)
    for k in ("b17on", "b17wd"):
        df[k] = df[k] + off - ve
    return df


def series_dict(df):
    return {(r, k): g.set_index("year")[k].astype(float).sort_index() for r, g in df.groupby("region") for k in IDX if k in g}


def yrs(ys):
    ys = np.sort(np.asarray(ys)); br = np.where(np.diff(ys) > 1)[0]
    a = np.r_[ys[0], ys[br + 1]]; b = np.r_[ys[br], ys[-1]]
    return "+".join(f"{x}-{y}" for x, y in zip(a, b))


def last_n(df, n=100):
    return df[df.year.isin(np.sort(df.year.unique())[-n:])]


def cmip_sets(meta):
    S = {}
    for m in CMIP:
        kh, kf = ("AWI-ESM-1-1-LR", "AWI-ESM-1-REcoM") if m == "AWI-ESM" else (m, m)
        full = dict(pi=load(kh, "pi"), mh=load(kh, "mh"), pi_f=load(kf, "pi"), hs=load(kf, "hs"))
        d = {k: last_n(v) if (v is not None and k != "hs") else v for k, v in full.items()}
        d.update({k + "_full": v for k, v in full.items() if k != "hs"})
        for k, v in d.items():
            if v is not None:
                meta.append(dict(model=m, set=k, source=kf if k in ("pi_f", "pi_f_full", "hs") else kh,
                                 years=yrs(v.year.unique()), n_years=v.year.nunique()))
        d = {k: (to_dve(v, VE) if v is not None else None) for k, v in d.items()}
        S[m] = {k: series_dict(v) if v is not None else None for k, v in d.items()}
    return S


def ours_sets():
    H = pd.read_csv(ROOT / "tab_land/regional_annual_holo.csv"); H = H[H["mask"] == "primary"]
    F = pd.read_csv(ROOT / "tab_land/regional_annual_ssp585.csv"); F = F[F["mask"] == "primary"]
    BH = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "data_unified/out_holo").glob("rows_*.csv"))])
    BH = BH[BH["mask"] == "primary"][["year", "region", "b17on", "b17wd"]]
    BF = pd.read_csv(ROOT / "data_unified/out_fut_ssp585/rows_1951.csv")
    BF = BF[BF["mask"] == "primary"][["year", "region", "b17on", "b17wd"]]
    BH = to_dve(BH, BH.year.map(lambda y: orbit.ve(int(y), False)).values)
    BF = to_dve(BF, BF.year.map(lambda y: orbit.ve(int(y), True)).values)
    hol = H.merge(BH, on=["year", "region"], how="left")
    fut = F.merge(BF, on=["year", "region"], how="left")
    fut = fut[(fut.year >= 1953) & (fut.year <= 2099)]
    return series_dict(hol), series_dict(fut)


def change(ref, x, kind):
    ref, x = ref.dropna(), x.dropna()
    t = welch_neff(ref.values, x.values)
    if kind == "pct":
        return 100 * t["delta"] / ref.mean(), t["p"]
    return t["delta"], t["p"]


def lam_change(ref, x, orbA, orbB):
    a, b = ref.mean(), x.mean()
    return lamd(b, *orbB) - lamd(a, *orbA)


def anomaly(s, ref, kind):
    return 100 * (s - ref) / ref if kind == "pct" else s - ref


def periods_cmip(d):
    out = {}
    if d["mh"] is not None and d["pi"] is not None:
        out["mh"] = (d["pi"], {k: v for k, v in d["mh"].items()}, ORB["piControl"], ORB["midHolocene"])
    if d["hs"] is not None and d["pi_f"] is not None:
        fut = {k: v.loc[2070:2099] for k, v in d["hs"].items()}
        his = {k: v.loc[1851:1900] for k, v in d["hs"].items()}
        orbF = tuple(np.mean([orbit.orbit_params(y, True) for y in range(2070, 2100)], 0))
        orbH = tuple(np.mean([orbit.orbit_params(y, True) for y in range(1851, 1901)], 0))
        out["ssp585"] = (d["pi_f"], fut, ORB["piControl"], orbF)
        out["ssp585_vs_hist"] = (his, fut, orbH, orbF)
    return out


def periods_ours(hol, fut):
    def sl(D, a, b):
        return {k: v.loc[a:b] for k, v in D.items()}
    def o(a, b, ssp):
        return tuple(np.mean([orbit.orbit_params(y, ssp) for y in range(a, b + 1)], 0))
    ref = sl(hol, 9701, 9800)
    return {"8ka": (ref, sl(hol, 1750, 1850), o(9701, 9800, False), o(1750, 1850, False)),
            "6ka": (ref, sl(hol, 3750, 3850), o(9701, 9800, False), o(3750, 3850, False)),
            "ssp585": (ref, sl(fut, 2070, 2099), o(9701, 9800, False), o(2070, 2099, True))}


def change_rows(model, P):
    rows, exc = [], []
    for per, (R, X, oa, ob) in P.items():
        for r in REG:
            for k, kind in IDX.items():
                if (r, k) not in R or (r, k) not in X:
                    continue
                d, p = change(R[(r, k)], X[(r, k)], kind)
                row = dict(model=model, period=per, region=r, index=k, unit={"pct": "%", "abs": "pp", "days": "d"}[kind],
                           change=d, p=p, n_ref=int(R[(r, k)].notna().sum()), n=int(X[(r, k)].notna().sum()))
                if kind == "days":
                    row["change_lamd"] = lam_change(R[(r, k)].dropna(), X[(r, k)].dropna(), oa, ob)
                rows.append(row)
            if (r, "rx1day") in R:
                rr, rs = R[(r, "rx1day")].mean(), R[(r, "summer_pr")].mean()
                x0 = (anomaly(R[(r, "rx1day")], rr, "pct") - anomaly(R[(r, "summer_pr")], rs, "pct")).dropna()
                x1 = (anomaly(X[(r, "rx1day")], rr, "pct") - anomaly(X[(r, "summer_pr")], rs, "pct")).dropna()
                t = welch_neff(x0.values, x1.values)
                exc.append(dict(model=model, period=per, region=r,
                                d_rx1day=100 * (X[(r, "rx1day")].mean() / rr - 1), d_summer_pr=100 * (X[(r, "summer_pr")].mean() / rs - 1),
                                excess=t["delta"], se=t["se"], p=t["p"]))
    return rows, exc


def mean8(E):
    agg = []
    for (m, per), g in E.groupby(["model", "period"]):
        if len(g) < 8:
            continue
        mu, s = g.excess.mean(), g.excess.std(ddof=1)
        h = stats.t.ppf(.975, len(g) - 1) * s / np.sqrt(len(g))
        agg.append(dict(model=m, period=per, region="mean8", excess=mu, ci95_lo=mu - h, ci95_hi=mu + h,
                        n_pos=int((g.excess > 0).sum()), n_sig_pos=int(((g.excess > 0) & (g.p < .05)).sum()),
                        n_sig_neg=int(((g.excess < 0) & (g.p < .05)).sum())))
    return pd.DataFrame(agg)


def windows(s, L, step, drop=None):
    s = s.dropna()
    if s.empty:
        return np.array([])
    y0, y1 = int(s.index.min()), int(s.index.max())
    out = []
    for a in range(y0, y1 - L + 2, step):
        b = a + L - 1
        if drop and not (b < drop[0] or a > drop[1]):
            continue
        x = s.loc[a:b]
        if len(x) >= np.ceil(2 * L / 3):
            out.append(x.mean())
    return np.array(out)


def range_rows(model, sets, fut, refser, rtypes):
    rows = []
    for r in REG:
        for k, kind in IDX.items():
            if (r, k) not in refser or (r, k) not in fut:
                continue
            ref = refser[(r, k)].mean()
            for rt in rtypes:
                for L, st in CONFIGS:
                    h = np.concatenate([windows(anomaly(D[(r, k)], RD[(r, k)].mean(), kind), L, st, drop)
                                        for D, RD, drop in sets[rt] if (r, k) in D and (r, k) in RD])
                    f = anomaly(fut[(r, k)].loc[2100 - L:2099], ref, kind).mean()
                    if len(h) == 0 or not np.isfinite(f):
                        continue
                    lo, hi = np.nanmin(h), np.nanmax(h)
                    rows.append(dict(model=model, region=r, index=k, rtype=rt, L=L, step=st, nwin=len(h), hmin=lo, hmax=hi,
                                     fut=f, outside=bool(f > hi or f < lo), beyond=f - hi if f > hi else (f - lo if f < lo else 0.0)))
    return rows


def sigma_rows(model, ref, tests):
    rows = []
    for r in REG:
        for k, kind in IDX.items():
            if (r, k) not in ref:
                continue
            a = ref[(r, k)].dropna(); mu = a.mean()
            an = anomaly(a, mu, kind).values
            s1 = np.std(an, ddof=1); r1 = lag1(an)
            ne = 30.0 if (not np.isfinite(r1) or r1 <= 0) else float(np.clip(30 * (1 - r1) / (1 + r1), 2, 30))
            s30 = s1 / np.sqrt(ne)
            for lab, X in tests.items():
                if (r, k) not in X:
                    continue
                d = anomaly(X[(r, k)].dropna(), mu, kind).mean()
                rows.append(dict(model=model, period=lab, region=r, index=k, change=d, sd1=s1, r1=r1, neff30=ne, sd30=s30,
                                 snr=d / s30, out2=bool(abs(d) > 2 * s30), out2r2=bool(abs(d) > 2 * np.sqrt(2) * s30)))
    return rows


def main():
    meta = []
    S = cmip_sets(meta)
    pd.DataFrame(meta).to_csv(HERE / "years_used.csv", index=False)
    hol, fut = ours_sets()
    C, E, Rg, Sg = [], [], [], []
    for m in CMIP:
        c, e = change_rows(m, periods_cmip(S[m]))
        C += c; E += e
        d = S[m]
        if d["hs"] is not None and d["pi_f"] is not None:
            sets = {"pi": [(d["pi_f"], d["pi_f"], None)], "pi_full": [(d["pi_f_full"], d["pi_f"], None)]}
            if d["mh"] is not None and d["pi"] is not None:
                sets["mhpi"] = [(d["pi_f"], d["pi_f"], None), (d["mh"], d["pi"], None)]
                sets["mhpi_full"] = [(d["pi_f_full"], d["pi_f"], None), (d["mh_full"], d["pi"], None)]
            Rg += range_rows(m, sets, d["hs"], d["pi_f"], list(sets))
            Sg += sigma_rows(m, d["pi_f"], {"ssp585": {k: v.loc[2070:2099] for k, v in d["hs"].items()}})
        if d["mh"] is not None and d["pi"] is not None:
            Sg += sigma_rows(m, d["pi"], {"mh": d["mh"]})
    c, e = change_rows(OURS, periods_ours(hol, fut))
    C += c; E += e
    ref0 = {k: v.loc[9701:9800] for k, v in hol.items()}
    sets = {"holo": [(hol, ref0, EV82)], "ka0": [(ref0, ref0, None)],
            "ka6ka0": [({k: v.loc[3750:3850] for k, v in hol.items()}, ref0, None), (ref0, ref0, None)],
            "ka8ka0": [({k: v.loc[1750:1850] for k, v in hol.items()}, ref0, None), (ref0, ref0, None)]}
    Rg += range_rows(OURS, sets, fut, ref0, list(sets))
    Sg += sigma_rows(OURS, ref0, {"ssp585": {k: v.loc[2070:2099] for k, v in fut.items()},
                                  "8ka": {k: v.loc[1750:1850] for k, v in hol.items()},
                                  "6ka": {k: v.loc[3750:3850] for k, v in hol.items()}})
    C = pd.DataFrame(C); E = pd.DataFrame(E); Rg = pd.DataFrame(Rg)
    E = pd.concat([E, mean8(E)], ignore_index=True)
    pd.DataFrame(Sg).to_csv(HERE / "sigma.csv", index=False, float_format="%.3f")
    C.to_csv(HERE / "changes.csv", index=False, float_format="%.3f")
    E.to_csv(HERE / "excess.csv", index=False, float_format="%.3f")
    Rg.to_csv(HERE / "range.csv", index=False, float_format="%.3f")
    rob = Rg.groupby(["model", "region", "index", "rtype"]).outside.all().reset_index(name="robust")
    m30 = Rg[(Rg.L == 30) & (Rg.step == 30)][["model", "region", "index", "rtype", "outside", "fut", "hmin", "hmax", "nwin"]]
    rob = rob.merge(m30, on=["model", "region", "index", "rtype"], how="left")
    rob.to_csv(HERE / "range_robust.csv", index=False, float_format="%.3f")
    cnt = rob.groupby(["model", "rtype", "index"]).agg(n_robust=("robust", "sum"), n_out30=("outside", "sum"),
                                                     regions=("region", lambda s: " ".join(s[rob.loc[s.index, "robust"]]))).reset_index()
    cnt.to_csv(HERE / "range_counts.csv", index=False)
    print(E[E.region == "mean8"].to_string(index=False))
    print(cnt.pivot_table(index=["model", "rtype"], columns="index", values="n_robust").to_string())


if __name__ == "__main__":
    main()
