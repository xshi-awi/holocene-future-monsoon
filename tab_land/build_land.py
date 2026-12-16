#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, netCDF4 as nc

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import REGIONS, SH_REG, region_box, W2D, NY, NX, SSPReader, HoloReader, HoloMonthly

EXT = ["rx1day", "rx5day", "prcptot", "sdii", "r95ptot", "p99freq", "cdd"]
REG = list(REGIONS)
mk = np.load(ROOT / "data_unified/ref/masks.npz")
with nc.Dataset(ROOT / "data_regdef/slm_t63.nc") as d:
    LAND = np.ma.getdata(np.squeeze(d["var172"][:])) > 0.5
MASKS = {"primary": mk["primary"], "land": mk["primary"] & LAND}
KEYS = [(m, r) for m in MASKS for r in REG]
CELL = {(m, r): region_box(r) & MASKS[m] for m, r in KEYS}
WMAT = np.zeros((NY * NX, len(KEYS)))
for j, k in enumerate(KEYS):
    w = np.where(CELL[k], W2D, 0.0).ravel(); WMAT[:, j] = w / w.sum()
DAYS_NH, DAYS_SH = np.array([31, 30, 31, 31, 30.]), np.array([30, 31, 31, 28, 31.])


def ext_table(sub):
    out = []
    for f in sorted((ROOT / "data_unified" / sub).glob("local_*.npz")):
        z = np.load(f); ys = z["years"]
        cols = {k: z[k] for k in EXT}
        for m, r in KEYS:
            c = CELL[(m, r)]; w = W2D[c]
            d = dict(year=ys, mask=m, region=r)
            for k in EXT:
                v = cols[k][:, c].astype("f8"); ok = np.isfinite(v)
                d[k] = (np.where(ok, v, 0) @ w) / (np.where(ok, 1.0, 0) @ w)
            out.append(pd.DataFrame(d))
    return pd.concat(out, ignore_index=True)


def holo_summer_monthly():
    M = HoloMonthly()
    ym = M.ym; nz = WMAT.any(1)
    reg = np.empty((len(ym), len(KEYS)))
    for i0 in range(0, len(ym), 1200):
        a = M.read(i0, i0 + 1200)
        reg[i0:i0 + len(a)] = a.reshape(len(a), -1)[:, nz] @ WMAT[nz]
    Y = np.arange(1500, 9802)
    A = np.full((len(Y), 12, len(KEYS)), np.nan)
    A[ym // 100 - 1500, ym % 100 - 1] = reg
    nh = np.einsum("ymk,m->yk", A[:-1, 4:9], DAYS_NH) / DAYS_NH.sum()
    sh = np.einsum("ymk,m->yk", np.concatenate([A[:-1, 10:12], A[1:, 0:3]], 1), DAYS_SH) / DAYS_SH.sum()
    rows = []
    for j, (m, r) in enumerate(KEYS):
        v = sh[:, j] if r in SH_REG else nh[:, j]
        rows.append(pd.DataFrame(dict(year=Y[:-1], mask=m, region=r, summer_pr=v)))
    return pd.concat(rows, ignore_index=True)


def summer_from_daily(reader, years):
    reg = {}
    for y in sorted(set(years) | {y + 1 for y in years}):
        a = reader.read(y)
        reg[y] = None if a is None else a.reshape(365, -1).astype("f8") @ WMAT
    rows = []
    for y in years:
        for j, (m, r) in enumerate(KEYS):
            if r in SH_REG:
                a, b = reg.get(y), reg.get(y + 1)
                val = np.nan if a is None or b is None else np.concatenate([a[304:, j], b[:90, j]]).mean()
            else:
                a = reg.get(y)
                val = np.nan if a is None else a[120:273, j].mean()
            rows.append(dict(year=y, mask=m, region=r, summer_pr=val))
    return pd.DataFrame(rows)


def main():
    cells = []
    for r in REG:
        cp, cl = CELL[("primary", r)], CELL[("land", r)]
        cells.append(dict(region=r, n_primary=int(cp.sum()), n_land=int(cl.sum()),
                          land_area_frac=W2D[cl].sum() / W2D[cp].sum()))
    cp = np.any([CELL[("primary", r)] for r in REG], 0); cl = np.any([CELL[("land", r)] for r in REG], 0)
    cells.append(dict(region="all8", n_primary=int(cp.sum()), n_land=int(cl.sum()), land_area_frac=W2D[cl].sum() / W2D[cp].sum()))
    pd.DataFrame(cells).to_csv(HERE / "cells.csv", index=False, float_format="%.3f")

    print("Holocene summer rainfall from monthly file", flush=True)
    hs = holo_summer_monthly()
    print("Holocene ETCCDI", flush=True)
    H = ext_table("out_holo").merge(hs, on=["year", "mask", "region"], how="outer")
    H = H[H.year.between(1500, 9800)].sort_values(["mask", "region", "year"])
    H.to_csv(HERE / "regional_annual_holo.csv", index=False, float_format="%.6g")

    for scn in ("ssp245", "ssp585"):
        print("SSP", scn, flush=True)
        fs = summer_from_daily(SSPReader(scn, holo=object()), list(range(1951, 2100)))
        F = ext_table(f"out_fut_{scn}").merge(fs, on=["year", "mask", "region"], how="left")
        F[F.year.between(1951, 2100)].sort_values(["mask", "region", "year"]).to_csv(
            HERE / f"regional_annual_{scn}.csv", index=False, float_format="%.6g")

    chk = []
    for src in ("holo", "ssp245", "ssp585"):
        off = pd.read_csv(ROOT / f"tab_coherence/regional_annual_{src}.csv")
        off = off[off["mask"] == "primary"].set_index(["year", "region"])
        mine = pd.read_csv(HERE / f"regional_annual_{src}.csv")
        mine = mine[mine["mask"] == "primary"].set_index(["year", "region"])
        j = off.join(mine, rsuffix="_new", how="inner")
        for k in ["summer_pr"] + EXT:
            for r in REG:
                g = j.xs(r, level="region")[[k, f"{k}_new"]].dropna()
                rel = (g[f"{k}_new"] / g[k] - 1).replace([np.inf, -np.inf], np.nan).dropna()
                chk.append(dict(src=src, var=k, region=r, n=len(g), mean_rel_diff=rel.mean(), max_abs_rel_diff=rel.abs().max(),
                                corr=g[k].corr(g[f"{k}_new"])))
    pd.DataFrame(chk).to_csv(HERE / "check_primary.csv", index=False, float_format="%.5g")

    print("daily windows", flush=True)
    yrs = list(range(1750, 1851)) + list(range(9701, 9801))
    dd = summer_from_daily(HoloReader(), yrs)
    j = dd.merge(hs, on=["year", "mask", "region"], suffixes=("_daily", "_monthly"))
    rows = []
    for (m, r), g in j.groupby(["mask", "region"]):
        out = dict(mask=m, region=r)
        for lab, (a, b) in (("ka0", (9701, 9800)), ("ka8", (1750, 1850))):
            x = g[g.year.between(a, b)]
            out[f"{lab}_daily"] = x.summer_pr_daily.mean(); out[f"{lab}_monthly"] = x.summer_pr_monthly.mean()
        out["d8_pct_daily"] = 100 * (out["ka8_daily"] / out["ka0_daily"] - 1)
        out["d8_pct_monthly"] = 100 * (out["ka8_monthly"] / out["ka0_monthly"] - 1)
        out["ka0_rel_diff_pct"] = 100 * (out["ka0_monthly"] / out["ka0_daily"] - 1)
        rows.append(out)
    pd.DataFrame(rows).to_csv(HERE / "check_daily_windows.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
