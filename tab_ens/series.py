#!/usr/bin/env python3
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
REG = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
M = pd.read_csv(HERE / "members.csv"); V = M[M.vote & (M.family == "P")][["region", "defn"]].drop_duplicates()
rows = []
for r in REG:
    keep = set(V[V.region == r].defn)
    A = {s: pd.read_csv(ROOT / f"data_ens/{r}/annual_{s}.csv") for s in ("holo", "fut_ssp585", "fut_ssp245")}
    A = {s: a[a.defn.isin(keep)] for s, a in A.items()}
    h = A["holo"]
    base = h[h.year.between(9701, 9800)].groupby("defn")[["on_dVE", "wd_dVE"]].mean()
    for var in ("on_dVE", "wd_dVE"):
        hh = h.assign(b=np.minimum(h.year // 100 * 100, 9700))
        cm = hh.groupby(["defn", "b"])[var].mean().unstack(0)
        cm = cm - base[var].reindex(cm.columns).values
        for b, v in cm.iterrows():
            v = v.dropna()
            rows.append(dict(region=r, src="holo", x=(8300 - (b + 50 - 1500)) / 1000, var=var, median=v.median(),
                             q25=v.quantile(.25), q75=v.quantile(.75), n=len(v),
                             regdef=v.get("exist_regdef", np.nan)))
        for s in ("fut_ssp585", "fut_ssp245"):
            f = A[s]; f = f[(f.year >= 1951) & ~f.year.isin([1951, 1952, 2100])]
            w = f.pivot_table(index="year", columns="defn", values=var).reindex(range(1951, 2101))
            rm = w.rolling(31, center=True, min_periods=25).mean() - base[var].reindex(w.columns).values
            for y, v in rm.loc[1966:2085].iterrows():
                v = v.dropna()
                rows.append(dict(region=r, src=s, x=y, var=var, median=v.median(), q25=v.quantile(.25),
                                 q75=v.quantile(.75), n=len(v), regdef=v.get("exist_regdef", np.nan)))
S = pd.DataFrame(rows); S.to_csv(HERE / "series.csv", index=False, float_format="%.3f")
print(S.groupby(["region", "src", "var"])["n"].agg(["min", "max"]).unstack("var").to_string())
