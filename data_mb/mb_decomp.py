#!/usr/bin/env python3
import os, sys, subprocess, tempfile
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import REGIONS, region_box, LAT, W2D
G = 9.81; SEC = 86400.0; PTOP = 1000.0
MON = ROOT / "data_ens/mon_echam"; MON_SPIM = ROOT / "data_ens/mon"; WIN = HERE / "win"; CLIM = HERE / "clim"; CLIM.mkdir(exist_ok=True)
SSP_KEYS = {"recent": [("eh2pi_hist", 1985, 2014)], "fut585": [("eh2pi_ssp585", 2070, 2099)],
            "fut245": [("eh2pi_ssp245", 2070, 2099)], "hist0": [("eh2pi_hist", 1953, 1982)]}
SEASON = {"NH": [5, 6, 7, 8, 9], "SH": [11, 12, 1, 2, 3]}
SEASON_ALT = {"NH": [6, 7, 8, 9], "SH": [12, 1, 2, 3]}
PAIRS = [("ka0", "ka80", "holo"), ("ka0", "ka75", "holo75"), ("pre82", "ev82", "ev82"), ("ka0", "fut585", "fut585"), ("ka0", "fut245", "fut245"),
         ("ka0", "recent", "hist"), ("recent", "fut585", "fut585r"), ("recent", "fut245", "fut245r"),
         ("recent_spim", "fut585_spim", "fut585r_spim"), ("recent_spim", "fut245_spim", "fut245r_spim")]


def _pick(ds, *names):
    for n in names:
        if n in ds:
            return ds[n]
    raise KeyError(f"none of {names} in {list(ds.data_vars)}")


def prepare(key):
    if key in ("ka80", "ka75", "ka0", "pre82", "ev82"):
        pl = xr.open_dataset(WIN / f"{key}_pl.nc"); qq = xr.open_dataset(WIN / f"{key}_q.nc")
        d2 = xr.open_dataset(WIN / f"{key}_2d.nc")
        u, v, q = _pick(pl, "u", "var131"), _pick(pl, "v", "var132"), _pick(qq, "q", "var133")
        t = _pick(pl, "t", "var130")
        ps = _pick(d2, "aps", "var134")
        pr = _pick(d2, "aprt") / 30.41667
        ev = _pick(d2, "evap", "var182") * SEC
        mon = np.arange(1, 13)
        out = xr.Dataset({k: (x.dims, np.asarray(x.values, "f4")) for k, x in
                          dict(u=u, v=v, q=q, t=t).items()}, coords={**{d: u[d] for d in u.dims if d != "time"}})
        out = out.rename({"time": "month"}).assign_coords(month=mon)
        for k, x in dict(ps=ps, pr=pr, evap=ev).items():
            out[k] = (("month", "lat", "lon"), np.asarray(x.values, "f4").reshape(12, len(out.lat), len(out.lon)))
    else:
        base, src = (key[:-5], MON_SPIM) if key.endswith("_spim") else (key, MON)
        files = [src / f"{e}_{y}.nc" for e, a, b in SSP_KEYS[base] for y in range(a, b + 1)]
        ds = xr.open_mfdataset(files, combine="nested", concat_dim="time", decode_times=False)
        mm = (np.floor(ds.time.values).astype(np.int64) // 100) % 100
        g = ds.assign_coords(month=("time", mm)).groupby("month").mean()
        out = xr.Dataset(dict(u=g["u"], v=g["v"], q=g["q"], t=g["t"], ps=g["aps"].squeeze(drop=True),
                              pr=(g["aprl"] + g["aprc"]).squeeze(drop=True) * SEC,
                              evap=g["evap"].squeeze(drop=True) * SEC)).load()
    out.attrs["source"] = f"data_mb/mb_decomp.py prepare {key}"
    out.to_netcdf(CLIM / f"{key}.nc")
    print("prepared", key, {k: out[k].shape for k in out.data_vars})


def dpres(plev, ps):
    p = np.asarray(plev, "f8"); order = np.argsort(p); ps_ = np.asarray(ps, "f8")[..., None, :, :]
    pk = p[order]
    mid = 0.5 * (pk[1:] + pk[:-1])
    top = np.concatenate([[PTOP], mid])[:, None, None]; bot = np.concatenate([mid, [np.inf]])[:, None, None]
    dp = np.clip(np.minimum(bot, ps_) - np.maximum(top, PTOP), 0, None)
    dp = np.where(pk[:, None, None] > ps_, 0.0, dp)
    out = np.empty_like(dp); out[..., order, :, :] = dp
    return out


def divergence(fu, fv, lat, lon, plev=None):
    with tempfile.TemporaryDirectory(dir=os.environ.get("MB_TMP", tempfile.gettempdir())) as t:
        nlev = fu.shape[1] if fu.ndim == 4 else 1
        lev = np.asarray(plev if plev is not None else [0.0], "f8")
        F = lambda a: (("time", "plev", "lat", "lon"), np.asarray(a, "f4").reshape(fu.shape[0], nlev, len(lat), len(lon)))
        ds = xr.Dataset(dict(u=F(fu), v=F(fv)), coords=dict(time=np.arange(fu.shape[0], dtype="f8"), plev=lev,
                                                            lat=lat, lon=lon))
        ds.time.attrs["units"] = "days since 2000-01-01"; ds.plev.attrs["units"] = "Pa"
        ds.u.attrs.update(code=131, table=128); ds.v.attrs.update(code=132, table=128)
        ds.to_netcdf(f"{t}/uv.nc")
        subprocess.run(f"cdo -s setgrid,t63grid {t}/uv.nc {t}/uvg.nc && cdo -s -t echam6 uv2dv {t}/uvg.nc {t}/dv.grb && cdo -s -f nc4 -t echam6 sp2gp -selcode,155 "
                       f"{t}/dv.grb {t}/div.nc", shell=True, check=True)
        d = xr.open_dataset(f"{t}/div.nc")
        return np.asarray(d[list(d.data_vars)[-1]].values, "f8").reshape(fu.shape)


def decomp(ref, exp, clim=None):
    clim = clim or CLIM
    R = xr.open_dataset(clim / f"{ref}.nc"); X = xr.open_dataset(clim / f"{exp}.nc")
    lat, lon, plev = R.lat.values, R.lon.values, R.plev.values
    if lat[0] < lat[-1]:
        raise ValueError("latitudes must run north to south for cdo uv2dv")
    ur, vr, qr = (R[k].values.astype("f8") for k in ("u", "v", "q"))
    ux, vx, qx = (X[k].values.astype("f8") for k in ("u", "v", "q"))
    dpr, dpx = dpres(plev, R.ps.values), dpres(plev, X.ps.values)
    du, dv, dq = ux - ur, vx - vr, qx - qr
    n = 12
    I = lambda a, dp: (a * dp).sum(1)
    fu1 = np.concatenate([I(ur * dq, dpr), I(du * qr, dpr), I(du * dq, dpr), I(ux * qx, dpx), I(ur * qr, dpr)])
    fv1 = np.concatenate([I(vr * dq, dpr), I(dv * qr, dpr), I(dv * dq, dpr), I(vx * qx, dpx), I(vr * qr, dpr)])
    d1 = -divergence(fu1, fv1, lat, lon) / G * SEC
    th, dy, nl, mean_x, mean_r = (d1[i * n:(i + 1) * n] for i in range(5))
    fu = np.concatenate([ur * dq, du * qr, du * dq]); fv = np.concatenate([vr * dq, dv * qr, dv * dq])
    div = divergence(fu, fv, lat, lon, plev)
    integ = lambda a: -(a * dpr).sum(1) / G * SEC
    th_l, dy_l, nl_l = integ(div[:n]), integ(div[n:2 * n]), integ(div[2 * n:])
    dmean = mean_x - mean_r
    pe_r = R.pr.values + R.evap.values; pe_x = X.pr.values + X.evap.values
    out = dict(dP=X.pr.values - R.pr.values, dE=-(X.evap.values - R.evap.values), dPE=pe_x - pe_r,
               dTH=th, dDY=dy, dNL=nl, dMEAN=dmean, dSRF=dmean - th - dy - nl, dTE=(pe_x - pe_r) - dmean,
               dTH_lev=th_l, dDY_lev=dy_l, dNL_lev=nl_l, dSRF_lev=dmean - th_l - dy_l - nl_l,
               P_ref=R.pr.values, MEANconv_ref=mean_r, PE_ref=pe_r)
    return {k: np.asarray(v, "f8") for k, v in out.items()}, lat, lon


def regional(terms, period, seasons=None):
    mk = np.load(ROOT / "data_unified/ref/masks.npz")["primary"]
    rows = []
    for reg in REGIONS:
        m = region_box(reg) & mk; w = W2D * m; w = w / w.sum()
        hemi = "SH" if reg in ("SAM", "SAF", "AUS") else "NH"
        for sname, S in (seasons or (("main", SEASON), ("alt", SEASON_ALT))):
            idx = [mm - 1 for mm in S[hemi]]
            row = dict(period=period, region=reg, season=sname, months=",".join(map(str, S[hemi])))
            for k, a in terms.items():
                row[k] = float((a[idx].mean(0) * w).sum())
            row["dP_pct"] = 100 * row["dP"] / row["P_ref"]
            rows.append(row)
    return rows


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare(sys.argv[2])
    elif cmd in ("decomp", "all"):
        pairs = [p for p in PAIRS if (cmd == "all" or (p[0], p[1]) == (sys.argv[2], sys.argv[3]))]
        TAB = ROOT / "tab_mb"; TAB.mkdir(exist_ok=True)
        rows = []
        for ref, exp, per in pairs:
            if not ((CLIM / f"{ref}.nc").exists() and (CLIM / f"{exp}.nc").exists()):
                print("skip", per, "(missing climatology)"); continue
            terms, lat, lon = decomp(ref, exp)
            np.savez_compressed(HERE / f"maps_{per}.npz", lat=lat, lon=lon, **terms)
            rows += regional(terms, per)
            print("done", per, flush=True)
        df = pd.DataFrame(rows)
        f = TAB / "mb_regional.csv"
        if f.exists() and cmd == "decomp":
            old = pd.read_csv(f); df = pd.concat([old[~old.period.isin(df.period.unique())], df])
        df.to_csv(f, index=False, float_format="%.4f")
        print(df[df.season == "main"][["period", "region", "dP", "dE", "dTH", "dDY", "dNL", "dSRF", "dTE"]].round(2).to_string())
