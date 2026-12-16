#!/usr/bin/env python3
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
for p in ("data_unified", "data_mb"):
    sys.path.insert(0, str(ROOT / p))
import mb_decomp as MB
from unified import REGIONS, region_box, W2D, SH2D

C = HERE / "mb" / "cmip"
TMP = os.environ.setdefault("MB_TMP", tempfile.gettempdir())
MDAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
NHS = np.isin(np.arange(12), [4, 5, 6, 7, 8]); SHS = np.isin(np.arange(12), [10, 11, 0, 1, 2])
LV = 2.5e6
PAIRS = {
    "AWI-ESM": [("mh", ("AWI-ESM-1-1-LR", "piControl"), ("AWI-ESM-1-1-LR", "midHolocene")),
                ("ssp585", ("AWI-ESM-1-REcoM", "piControl"), ("AWI-ESM-1-REcoM", "ssp585")),
                ("ssp585_vs_hist", ("AWI-ESM-1-REcoM", "historical"), ("AWI-ESM-1-REcoM", "ssp585"))]}
for m in ["CESM2", "FGOALS-f3-L", "GISS-E2-1-G", "INM-CM4-8", "IPSL-CM6A-LR", "MIROC-ES2L", "MPI-ESM1-2-LR", "MRI-ESM2-0",
          "NESM3", "NorESM1-F"]:
    PAIRS[m] = [("mh", (m, "piControl"), (m, "midHolocene")), ("ssp585", (m, "piControl"), (m, "ssp585")),
                ("ssp585_vs_hist", (m, "historical"), (m, "ssp585"))]


def load(model, exp):
    f = lambda v: C / f"{model}_{exp}_{v}.nc"
    if not all(f(v).exists() for v in ("ua", "va", "hus", "ps", "pr", "evspsbl")):
        return None
    o = {}
    for v, k in (("ua", "u"), ("va", "v"), ("hus", "q")):
        d = xr.open_dataset(f(v), decode_times=False)[v]
        a = d.values.astype("f8"); a[np.abs(a) > 1e10] = np.nan
        o[k] = np.nan_to_num(a)
        o["plev"] = d.plev.values.astype("f8"); o["lat"] = d.lat.values.astype("f8"); o["lon"] = d.lon.values.astype("f8")
    o["ps"] = xr.open_dataset(f("ps"), decode_times=False)["ps"].values.astype("f8")
    assert np.nanmax(o["ps"]) < 1.2e5 and np.nanmin(o["ps"]) > 3e4, "ps out of range" 
    o["pr"] = xr.open_dataset(f("pr"), decode_times=False)["pr"].values.astype("f8") * 86400.0
    de = xr.open_dataset(f("evspsbl"), decode_times=False)
    ev = de["hfls"].values / LV if "hfls" in de else de["evspsbl"].values
    o["evap"] = -ev.astype("f8") * 86400.0
    if o["plev"].max() < 2000:
        o["plev"] = o["plev"] * 100.0
    return o


def to_t63(fields, lat, lon):
    with tempfile.TemporaryDirectory(dir=TMP) as t:
        ds = xr.Dataset({k: (("time", "lat", "lon"), np.asarray(v, "f4")) for k, v in fields.items()},
                        coords=dict(time=np.arange(next(iter(fields.values())).shape[0], dtype="f8"), lat=lat, lon=lon))
        ds.lat.attrs.update(units="degrees_north", standard_name="latitude")
        ds.lon.attrs.update(units="degrees_east", standard_name="longitude")
        ds.time.attrs["units"] = "days since 2000-01-01"
        ds.to_netcdf(f"{t}/in.nc")
        subprocess.run(f"cdo -s remapbil,t63grid {t}/in.nc {t}/out.nc", shell=True, check=True)
        d = xr.open_dataset(f"{t}/out.nc")
        out = {k: np.asarray(d[k].values, "f8") for k in fields}
        return out, d.lat.values, d.lon.values


def domain(pr12):
    w = MDAYS[:, None, None]
    pm = (pr12[NHS] * w[NHS]).sum(0) / MDAYS[NHS].sum(); pn = (pr12[SHS] * w[SHS]).sum(0) / MDAYS[SHS].sum()
    ps = np.where(SH2D, pn, pm); pw = np.where(SH2D, pm, pn)
    tot = (pr12 * w).sum(0); ss = np.where(SH2D, (pr12[SHS] * w[SHS]).sum(0), (pr12[NHS] * w[NHS]).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((ps - pw) > 2.0) & (ss / tot > 0.55)


def decomp(R, X):
    dpr, dpx = MB.dpres(R["plev"], R["ps"]), MB.dpres(X["plev"], X["ps"])
    du, dv, dq = X["u"] - R["u"], X["v"] - R["v"], X["q"] - R["q"]
    I = lambda a, dp: (a * dp).sum(1)
    fu = np.concatenate([I(R["u"] * dq, dpr), I(du * R["q"], dpr), I(du * dq, dpr), I(X["u"] * X["q"], dpx), I(R["u"] * R["q"], dpr)])
    fv = np.concatenate([I(R["v"] * dq, dpr), I(dv * R["q"], dpr), I(dv * dq, dpr), I(X["v"] * X["q"], dpx), I(R["v"] * R["q"], dpr)])
    T, lat, lon = to_t63(dict(fu=fu, fv=fv), R["lat"], R["lon"])
    T.update(to_t63(dict(prr=R["pr"], prx=X["pr"], evr=R["evap"], evx=X["evap"]), R["lat"], R["lon"])[0])
    d1 = -MB.divergence(T["fu"], T["fv"], lat, lon) / MB.G * MB.SEC
    th, dy, nl, mx, mr = (d1[i * 12:(i + 1) * 12] for i in range(5))
    pe_r, pe_x = T["prr"] + T["evr"], T["prx"] + T["evx"]
    dmean = mx - mr
    return dict(dP=T["prx"] - T["prr"], dE=-(T["evx"] - T["evr"]), dPE=pe_x - pe_r, dTH=th, dDY=dy, dNL=nl, dMEAN=dmean,
                dSRF=dmean - th - dy - nl, dTE=(pe_x - pe_r) - dmean, P_ref=T["prr"]), lat, lon


def regional(terms, dom, model, period):
    rows = []
    for reg in REGIONS:
        m = region_box(reg) & dom
        if m.sum() == 0:
            continue
        w = W2D * m; w = w / w.sum()
        idx = SHS if reg in ("SAM", "SAF", "AUS") else NHS
        row = dict(model=model, period=period, region=reg, ncell=int(m.sum()))
        for k, a in terms.items():
            row[k] = float((a[idx].mean(0) * w).sum())
        row["dP_pct"] = 100 * row["dP"] / row["P_ref"]
        rows.append(row)
    return rows


def run(key):
    rows, cache = [], {}
    for per, r, x in PAIRS[key]:
        R = cache.get(r) or load(*r); X = cache.get(x) or load(*x)
        if R is None or X is None:
            print(key, per, "missing climatology, skipped", flush=True)
            continue
        cache[r], cache[x] = R, X
        pic = ("AWI-ESM-1-1-LR" if per == "mh" else r[0], "piControl") if key == "AWI-ESM" else (r[0], "piControl")
        P = cache.get(pic) or load(*pic)
        terms, lat, lon = decomp(R, X)
        assert np.allclose(lat, MB_LAT, atol=1e-3), "T63 latitudes differ from this model's grid"
        dom = domain(to_t63(dict(p=P["pr"]), P["lat"], P["lon"])[0]["p"])
        rows += regional(terms, dom, key, per)
        print(key, per, "done", flush=True)
    return rows


if __name__ == "__main__":
    from unified import LAT as MB_LAT
    keys = sys.argv[1:] or list(PAIRS)
    out = HERE / "mb_regional_cmip.csv"
    rows = []
    for k in keys:
        try:
            rows += run(k)
        except Exception as e:
            print("FAILED", k, repr(e), flush=True)
    df = pd.DataFrame(rows)
    if out.exists() and sys.argv[1:]:
        old = pd.read_csv(out); df = pd.concat([old[~old.model.isin(df.model.unique())], df])
    df.to_csv(out, index=False, float_format="%.4f")
    print(df[["model", "period", "region", "dP", "dTH", "dDY", "dTE"]].round(2).to_string(index=False))
