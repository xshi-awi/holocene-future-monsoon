#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_ens"))
import enslib as E
REG = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
VOTECOL = {"SAS": "member", "EAS": "vote", "WNP": "vote", "NAF": "role", "NAM": "vote", "SAM": "vote",
           "SAF": "counted", "AUS": "in_consensus"}
TRUE = {"main", "True", "true", "1", "1.0"}
PERIODS = ["holo", "holo75", "fut585", "fut245", "hist", "fut585r", "fut245r", "holo33"]
VARS = ["on_dVE", "wd_dVE", "len"]


def members():
    out = []
    for r in REG:
        d = pd.read_csv(ROOT / f"data_ens/{r}/defs.csv")
        d["vote"] = d[VOTECOL[r]].astype(str).isin(TRUE)
        dl = pd.read_csv(ROOT / f"data_ens/{r}/deltas.csv")
        dl = dl.drop(columns=[c for c in ("family", "vote") if c in dl]).merge(
            d[["defn", "family", "vote"]], on="defn", how="left")
        dl["region"] = r
        out.append(dl[["region", "defn", "family", "vote", "kind", "period", "var", "delta", "se", "p",
                       "mean_ref", "mean_new"]])
    M = pd.concat(out)
    return M


def verdict(x, p):
    x = np.asarray(x, float); p = np.asarray(p, float); ok = np.isfinite(x)
    x, p = x[ok], p[ok]; n = len(x)
    if n == 0:
        return dict(n=0)
    npos, nneg = int((x > 0).sum()), int((x < 0).sum())
    sgn = 1 if npos >= nneg else -1
    share = max(npos, nneg) / n
    sig = np.isfinite(p) & (p < 0.05)
    s_maj = int((sig & (np.sign(x) == sgn)).sum()); s_min = int((sig & (np.sign(x) == -sgn)).sum())
    if share >= 0.8 and s_maj >= n / 2 and s_min == 0:
        v = "consensus"
    elif share >= 2 / 3 and s_maj >= 2 and s_min == 0:
        v = "majority"
    elif share >= 2 / 3:
        v = "lean"
    else:
        v = "divergent"
    return dict(n=n, n_pos=npos, n_neg=nneg, share=share, sig_major=s_maj, sig_minor=s_min,
                median=float(np.median(x)), q25=float(np.percentile(x, 25)), q75=float(np.percentile(x, 75)),
                vmin=float(x.min()), vmax=float(x.max()), sign=sgn, verdict=v)


def summary(M):
    rows = []
    V = M[M.vote]
    for (r, per, var), g in V.groupby(["region", "period", "var"]):
        for st, gg in (("P", g[g.family == "P"]), ("all", g)):
            if st == "all" and (g.family != "P").sum() == 0:
                continue
            row = dict(region=r, period=per, var=var, set=st, **verdict(gg.delta, gg.p))
            rd = g[g.defn == "exist_regdef"]
            if len(rd):
                row.update(regdef=float(rd.delta.iloc[0]), regdef_p=float(rd.p.iloc[0]))
            rows.append(row)
    return pd.DataFrame(rows)


def lam_holo(M, per="holo", win=(1750, 1850)):
    rows = []
    for r in REG:
        A = pd.read_csv(ROOT / f"data_ens/{r}/annual_holo.csv")
        mm = M[(M.region == r) & M.vote & (M.family == "P") & (M.period == per)]
        for dname, g in A[A.defn.isin(set(mm.defn))].groupby("defn"):
            res = dict(region=r, defn=dname, period=per)
            for k in ("on", "wd"):
                off = mm[(mm.defn == dname) & (mm["var"] == f"{k}_dVE")]
                if not len(off):
                    continue
                dv, dl = [], []
                for (a0, a1) in (win, (9701, 9800)):
                    x = g[(g.year >= a0) & (g.year <= a1)].dropna(subset=[f"{k}_cal"])
                    dv.append(x[f"{k}_dVE"].mean())
                    dl.append(np.nanmean(E.solar_lon(x[f"{k}_cal"].values, x.year.values, "holo")) if len(x) >= 10 else np.nan)
                res[f"{k}_calendar"] = (dv[0] - dv[1]) - (dl[0] - dl[1]) * 365.2422 / 360
                res[f"{k}_ddVE"] = float(off.delta.iloc[0])
                res[f"{k}_dlam_days"] = res[f"{k}_ddVE"] - res[f"{k}_calendar"]
            rows.append(res)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    M = members(); M.to_csv(HERE / "members.csv", index=False, float_format="%.3f")
    S = summary(M); S.to_csv(HERE / "summary.csv", index=False, float_format="%.3f")
    L = pd.concat([lam_holo(M, "holo", (1750, 1850)), lam_holo(M, "holo75", (2150, 2250))])
    L.to_csv(HERE / "lam_holo.csv", index=False, float_format="%.3f")
    show = S[(S.set == "P") & S.period.isin(["holo", "fut585", "fut245"]) & (S["var"] != "len")]
    print(show.pivot_table(index="region", columns=["period", "var"], values="median").round(1).reindex(REG).to_string())
    print(show.pivot_table(index="region", columns=["period", "var"], values="verdict", aggfunc="first").reindex(REG).to_string())
    print(L[L.period == "holo"].groupby("region")[["on_ddVE", "on_dlam_days", "on_calendar", "wd_ddVE", "wd_dlam_days", "wd_calendar"]].median().round(1).reindex(REG).to_string())
