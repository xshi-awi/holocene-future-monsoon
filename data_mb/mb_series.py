#!/usr/bin/env python3
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import mb_decomp as MB
CC = HERE / "clim_cent"; CC.mkdir(exist_ok=True)
NHm, SHm = [4, 5, 6, 7, 8], [10, 11, 0, 1, 2]
LAT = MB.LAT


def local_summer(a):
    return np.where((LAT >= 0)[:, None], a[NHm].mean(0), a[SHm].mean(0))


def cent_clim(c):
    f = CC / f"c{c}.nc"
    if f.exists():
        return
    d = xr.open_dataset(HERE / f"cent/c{c}.nc")
    pick = MB._pick
    u, v, q = pick(d, "u", "var131"), pick(d, "v", "var132"), pick(d, "q", "var133")
    ps = pick(d, "aps", "var134"); pr = pick(d, "aprt") / 30.41667; ev = pick(d, "evap", "var182") * MB.SEC
    out = xr.Dataset({k: (x.dims, np.asarray(x.values, "f4")) for k, x in dict(u=u, v=v, q=q).items()},
                     coords={dd: u[dd] for dd in u.dims if dd != "time"}).rename({"time": "month"})
    out = out.assign_coords(month=np.arange(1, 13))
    for k, x in dict(ps=ps, pr=pr, evap=ev).items():
        out[k] = (("month", "lat", "lon"), np.asarray(x.values, "f4").reshape(12, len(out.lat), len(out.lon)))
    out.to_netcdf(f)


def fut_clim(scn, y0, y1):
    key = f"{scn}_{y0}"
    fw = HERE / f"fut_win/{key}.nc"
    if fw.exists() and not (MB.CLIM / f"{key}.nc").exists():
        g = xr.open_dataset(fw, decode_times=False)
        out = xr.Dataset(dict(u=g["u"], v=g["v"], q=g["q"], t=g["t"], ps=g["aps"].squeeze(drop=True),
                              pr=(g["aprl"] + g["aprc"]).squeeze(drop=True) * MB.SEC,
                              evap=g["evap"].squeeze(drop=True) * MB.SEC)).rename({"time": "month"})
        out = out.assign_coords(month=np.arange(1, 13)).load()
        out.to_netcdf(MB.CLIM / f"{key}.nc")
    if not (MB.CLIM / f"{key}.nc").exists():
        exps = [("eh2pi_hist", y0, min(y1, 2014))] if y0 <= 2014 else []
        if y1 > 2014:
            exps.append((f"eh2pi_{scn}", max(y0, 2015), y1))
        MB.SSP_KEYS[key] = exps
        MB.prepare(key)
    return key


def ols(xs, ys):
    X = np.asarray(xs, float); Y = np.stack(ys); Xa = X - X.mean()
    return np.tensordot(Xa, Y - Y.mean(0), 1) / (Xa ** 2).sum()


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    cents = list(range(1500, 9800, 100))
    if part in ("holo", "all"):
        rows, maps = [], {}
        for c in cents:
            cent_clim(c)
        for c in cents[:-1]:
            t, lat, lon = MB.decomp("c9700", f"c{c}", clim=CC)
            for r in MB.regional(t, "holo", seasons=(("main", MB.SEASON),)):
                rows.append(dict(src="holo", x=(8300 - (c + 50 - 1500)) / 1000, **r))
            maps[f"holo_{c}"] = np.stack([local_summer(t[k]) for k in ("dP", "dTH", "dDY")])
            print("century", c, flush=True)
        hc = [c for c in cents[:-1] if c != 1600]
        tr = {f"holo_{k}": 1000 * ols([c + 50 for c in hc], [maps[f"holo_{c}"][i] for c in hc])
              for i, k in enumerate(("dP", "dTH", "dDY"))}
        pd.DataFrame(rows).to_csv(ROOT / "tab_mb/mb_series_holo.csv", index=False, float_format="%.4f")
        np.savez_compressed(HERE / "series_maps_holo.npz", lat=lat, lon=lon, **{k: v.astype("f4") for k, v in maps.items()}, **tr)
    if part in ("fut", "all"):
        rows, maps = [], {}
        ys = list(range(1960, 2071, 10))
        for scn in ("ssp585", "ssp245"):
            for y0 in ys:
                key = fut_clim(scn, y0, y0 + 29)
                t, lat, lon = MB.decomp("ka0", key)
                for r in MB.regional(t, scn, seasons=(("main", MB.SEASON),)):
                    rows.append(dict(src=scn, x=y0 + 14.5, **r))
                maps[f"{scn}_{y0}"] = np.stack([local_summer(t[k]) for k in ("dP", "dTH", "dDY")])
                print(scn, y0, flush=True)
        tr = {f"{scn}_{k}": 100 * ols([y + 14.5 for y in ys], [maps[f"{scn}_{y}"][i] for y in ys])
              for scn in ("ssp585", "ssp245") for i, k in enumerate(("dP", "dTH", "dDY"))}
        pd.DataFrame(rows).to_csv(ROOT / "tab_mb/mb_series_fut.csv", index=False, float_format="%.4f")
        np.savez_compressed(HERE / "series_maps_fut.npz", lat=lat, lon=lon, **{k: v.astype("f4") for k, v in maps.items()}, **tr)
