#!/usr/bin/env python3
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_regdef")); sys.path.insert(0, str(ROOT / "data_unified"))
import orbit
from unified import REF
REG = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
IDX = ["summer_pr", "annual_pr", "sdii", "rx1day", "rx5day", "prcptot", "r95ptot", "p99freq", "cdd"]
PCT = ["summer_pr", "annual_pr", "sdii", "rx1day", "rx5day", "prcptot"]


def load():
    out = []
    for s in ("holo", "ssp585", "ssp245"):
        d = pd.read_csv(ROOT / f"tab_coherence/regional_annual_{s}.csv")
        out.append(d[d["mask"] == "primary"].assign(src=s))
    return pd.concat(out)


def series(d):
    k0 = d[(d.src == "holo") & d.year.between(9701, 9800)].groupby("region")[IDX].mean()
    rows = []
    h = d[d.src == "holo"].copy(); h["bin"] = np.minimum(h.year // 100 * 100, 9700)
    for (r, b), g in h.groupby(["region", "bin"]):
        rows.append(dict(src="holo", region=r, year=b + 50, ka=(8300 - (b + 50 - 1500)) / 1000, **g[IDX].mean().to_dict()))
    for s in ("ssp585", "ssp245"):
        f = d[d.src == s].copy()
        for r, g in f.groupby("region"):
            g = g.set_index("year")[IDX].copy()
            g.loc[[1951, 1952, 2100]] = np.nan
            rm = g.rolling(31, center=True, min_periods=25).mean()
            for y, v in rm.loc[1966:2085].iterrows():
                rows.append(dict(src=s, region=r, year=y, ka=(1950 - y) / 1000, **v.to_dict()))
    S = pd.DataFrame(rows)
    for c in IDX:
        base = S.region.map(k0[c])
        S[c] = 100 * (S[c] / base - 1) if c in PCT else S[c] - base
    return S, k0


PERW = {"holo": (("holo", 9701, 9800), ("holo", 1750, 1850)), "holo75": (("holo", 9701, 9800), ("holo", 2150, 2250)),
        "hist": (("holo", 9701, 9800), ("ssp585", 1985, 2014)), "ssp585": (("holo", 9701, 9800), ("ssp585", 2070, 2099)),
        "ssp245": (("holo", 9701, 9800), ("ssp245", 2070, 2099)),
        "ssp585r": (("ssp585", 1985, 2014), ("ssp585", 2070, 2099)), "ssp245r": (("ssp245", 1985, 2014), ("ssp245", 2070, 2099))}


def windows(d, k0):
    sys.path.insert(0, str(ROOT / "data_unified")); import sigtest
    rows = []
    for per, ((sa, a0, a1), (sb, b0, b1)) in PERW.items():
        for r in REG:
            A = d[(d.src == sa) & (d.region == r) & d.year.between(a0, a1)]
            B = d[(d.src == sb) & (d.region == r) & d.year.between(b0, b1)]
            row = dict(period=per, region=r)
            for k in IDX:
                t = sigtest.welch_neff(A[k].values, B[k].values)
                row[k] = 100 * t["delta"] / A[k].mean() if k in PCT else t["delta"]
                row[f"{k}_p"] = t["p"]
                row[f"ka0_{k}"] = k0.loc[r, k]
            rows.append(row)
    return pd.DataFrame(rows)


def seasonal():
    GR = {r: (np.arange(105, 470) if r in ("SAM", "SAF", "AUS") else np.arange(-75, 290)) for r in REG}
    out = {f"dve_{r}": GR[r] for r in REG}
    W = {"ka80": ("out_holo", 1750, 1850, False), "ka75": ("out_holo", 2150, 2250, False), "ka0": ("out_holo", 9701, 9800, False),
         "recent": ("out_fut_ssp585", 1985, 2014, True), "fut585": ("out_fut_ssp585", 2070, 2099, True),
         "fut245": ("out_fut_ssp245", 2070, 2099, True)}
    for w, (sub, a, b, ssp) in W.items():
        acc = {r: [] for r in REG}
        for f in sorted(glob.glob(str(ROOT / f"data_unified/{sub}/regional_*.npz"))):
            z = np.load(f); yrs = z["years"]
            for i, y in enumerate(yrs):
                if not (a <= y <= b):
                    continue
                ve = orbit.ve(int(y), ssp)
                for r in REG:
                    x = z[f"primary_{r}"][i].astype("f8")
                    if not np.isfinite(x).all():
                        continue
                    nxt = z[f"primary_{r}"][i + 1].astype("f8") if i + 1 < len(yrs) else np.full(365, np.nan)
                    xx = np.concatenate([x, nxt]); dd = np.arange(730) - ve
                    acc[r].append(np.interp(GR[r], dd, xx, left=np.nan, right=np.nan))
        for r in REG:
            c = np.nanmean(np.array(acc[r]), 0)
            out[f"{w}_{r}"] = np.convolve(np.pad(c, 2, mode="edge"), np.ones(5) / 5, "valid")
    for w in ("ka80", "ka75", "recent", "fut585", "fut245"):
        for r in REG:
            out[f"d_{w}_{r}"] = out[f"{w}_{r}"] - out[f"ka0_{r}"]
    return out


if __name__ == "__main__":
    d = load()
    S, k0 = series(d)
    S.to_csv(HERE / "series.csv", index=False, float_format="%.4f")
    W = windows(d, k0)
    W.to_csv(HERE / "windows.csv", index=False, float_format="%.4f")
    np.savez_compressed(HERE / "seasonal.npz", **seasonal())
    print(W[W.period.isin(["holo", "ssp585"])][["period", "region", "summer_pr", "summer_pr_p", "sdii", "rx1day", "r95ptot", "cdd"]].round(2).to_string())
