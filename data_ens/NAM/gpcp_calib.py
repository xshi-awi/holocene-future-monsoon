#!/usr/bin/env python3
import json
import numpy as np, pandas as pd, netCDF4 as nc
import nam_common as N
E = N.E
GP = __import__("os").path.expandvars("$ET_ICDC_ROOT/atmosphere/gpcp/DATA/daily/gpcp_v01r03_daily_alltime.nc")
ORIG = {"nwmex": 1.0, "swmex": 2.0, "gf21": 1.3}
MON = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def obs_series(b):
    with nc.Dataset(GP) as d:
        la = d["latitude"][:]; lo = d["longitude"][:]; lo = np.where(lo > 180, lo - 360, lo)
        t = nc.num2date(d["time"][:], d["time"].units, d["time"].calendar)
        pts = isinstance(b, list)
        if pts:
            iy = np.where((la >= 13) & (la <= 33))[0]; ix = np.where((lo >= -115) & (lo <= -94))[0]
        else:
            iy = np.where((la >= b[0]) & (la <= b[1]))[0]; ix = np.where((lo >= b[2]) & (lo <= b[3]))[0]
        p = d["precip"][:, iy.min():iy.max() + 1, ix.min():ix.max() + 1]
    p = np.ma.filled(p.astype("f8"), np.nan)
    LA = la[iy.min():iy.max() + 1][:, None] * np.ones(len(ix))
    w = np.cos(np.deg2rad(LA))
    if pts:
        LO = np.ones(len(LA))[:, None] * lo[ix.min():ix.max() + 1]
        m = np.zeros(LA.shape, bool)
        for a_, o_ in b:
            m |= (np.abs(LA - a_) < 1) & (np.abs(LO - o_) < 1.25)
        w = w * m
    s = np.nansum(p * w, (1, 2)) / np.nansum(np.isfinite(p) * w, (1, 2))
    yr = np.array([x.year for x in t]); mo = np.array([x.month for x in t]); dy = np.array([x.day for x in t])
    keep = (yr >= 1997) & (yr <= 2018) & ~((mo == 2) & (dy == 29))
    return s[keep].reshape(-1, 365)


def main():
    yrs, g, _ = E.load(N.REG, "holo")
    sel = np.where((yrs >= 9701) & (yrs <= 9800))[0]
    out, rows = {}, []
    for k, T in ORIG.items():
        o = obs_series(N.OBS_BOX[k])
        m = E.area_mean(g[sel[0]:sel[-1] + 1], N.DOM[k], N.W)
        q = float(np.mean(o < T))
        Tq = float(np.quantile(m, q)); Tr = float(T * m.mean() / o.mean())
        out[k] = dict(T_orig=T, q_obs=q, T_quantile=Tq, T_annual_ratio=Tr, Pbar_obs=float(o.mean()),
                      Pbar_mod=float(m.mean()), n_obs_years=int(o.shape[0]))
        for src, a in (("gpcp_1997_2018", o), ("model_ka0", m)):
            rows.append(dict(domain=k, src=src, **{f"m{i + 1:02d}": a[:, MON == i].mean() for i in range(12)},
                             annual=a.mean()))
        print(k, out[k])
    json.dump(out, open(N.HERE / "thresholds.json", "w"), indent=1)
    pd.DataFrame(rows).to_csv(N.HERE / "calib_clim.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
