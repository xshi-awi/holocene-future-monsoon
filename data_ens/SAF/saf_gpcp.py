#!/usr/bin/env python3
import numpy as np, xarray as xr
from saf_common import HERE, cells, load_dom

GP = __import__("os").path.expandvars("$ET_ICDC_ROOT/atmosphere/gpcp/DATA/daily/gpcp_v01r03_daily_alltime.nc")
Y0, Y1 = 1997, 2018


def t63_bounds(lat_all):
    la = np.sort(np.unique(lat_all))
    mid = 0.5 * (la[1:] + la[:-1])
    lo = np.concatenate([[la[0] - (mid[0] - la[0])], mid]); hi = np.concatenate([mid, [la[-1] + (la[-1] - mid[-1])]])
    return {float(x): (float(a), float(b)) for x, a, b in zip(la, lo, hi)}


def run_sums(x, n):
    cs = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0)])
    out = np.full(x.shape, np.nan); out[n - 1:] = cs[n:] - cs[:-n]
    return out


def main():
    c = cells(); dom = c["dom"]
    lat, lon = c["lat"][dom], c["lon"][dom]
    bnd = t63_bounds(c["lat"])
    ds = xr.open_dataset(GP)
    sub = ds["precip"].sel(time=slice(f"{Y0}-07-01", f"{Y1 + 1}-06-30"), latitude=slice(-37, 1), longitude=slice(6, 54))
    t = sub["time"].to_index()
    keep = ~((t.month == 2) & (t.day == 29))
    P = sub.values[keep].astype("f8")
    P[P < 0] = np.nan
    glat = (sub.latitude.values + 0.5) if sub.latitude.values[0] % 1 == 0 else sub.latitude.values
    glon = (sub.longitude.values + 0.5) if sub.longitude.values[0] % 1 == 0 else sub.longitude.values
    obs = np.full((P.shape[0], len(lat)), np.nan)
    for k, (la, lo) in enumerate(zip(lat, lon)):
        a, b = bnd[float(la)]
        mi = (glat >= a) & (glat < b); mj = (glon >= lo - 0.9375) & (glon < lo + 0.9375)
        obs[:, k] = np.nanmean(P[:, mi][:, :, mj].reshape(P.shape[0], -1), 1)
    nyr = Y1 - Y0 + 1
    assert obs.shape[0] == nyr * 365, obs.shape
    years, D = load_dom("fut_ssp585", dom)
    i0 = int(np.where(years == Y0)[0][0])
    mod = np.concatenate([D[i0, 181:]] + [D[i0 + j] for j in range(1, nyr)] + [D[i0 + nyr, :181]], 0).astype("f8")
    assert mod.shape == obs.shape
    out = {}
    sday = np.tile(np.arange(365), nyr); ndjfm = (sday >= 123) & (sday < 274)
    ratio = np.nanmean(mod[ndjfm], 0) / np.nanmean(obs[ndjfm], 0)
    out["ratio_ndjfm"] = ratio
    out["mod_ndjfm"], out["obs_ndjfm"] = np.nanmean(mod[ndjfm], 0), np.nanmean(obs[ndjfm], 0)
    for n, thr, key in ((10, 25.0, "25"), (20, 20.0, "20")):
        so, sm = run_sums(obs, n), run_sums(mod, n)
        out[f"thr{key}"] = thr * ratio
        p = np.array([np.mean(so[ndjfm & np.isfinite(so[:, k]), k] < thr) for k in range(len(lat))])
        q = np.array([np.nanquantile(sm[ndjfm, k], p[k]) if 0 < p[k] < 1 else np.nan for k in range(len(lat))])
        out[f"p{key}_ndjfm"], out[f"thr{key}_qm"] = p, q
    out["obs_mean"] = np.nanmean(obs, 0); out["mod_mean"] = mod.mean(0)
    out["lat"], out["lon"] = lat, lon
    np.savez(HERE / "tad_thresholds.npz", **out)
    w = c["w"][dom]
    def wm(x):
        ok = np.isfinite(x); return float((x[ok] * w[ok]).sum() / w[ok].sum())
    print(f"domain mean rain 1997-2019: GPCP {wm(out['obs_mean']):.2f}, model {wm(out['mod_mean']):.2f} mm/day")
    print(f"NDJFM model/GPCP ratio: domain-weighted {wm(out['ratio_ndjfm']):.3f}, cell 10-50-90% "
          f"{np.nanpercentile(out['ratio_ndjfm'], [10, 50, 90]).round(2)}")
    for key in ("25", "20"):
        print(f"thr{key}: linear scaling median {np.nanmedian(out['thr' + key]):.1f} mm (10-90% "
              f"{np.nanpercentile(out['thr' + key], 10):.1f}-{np.nanpercentile(out['thr' + key], 90):.1f}); "
              f"NDJFM quantile mapping: p median {np.nanmedian(out['p' + key + '_ndjfm']):.3f}, thr median "
              f"{np.nanmedian(out['thr' + key + '_qm']):.1f} mm (10-90% {np.nanpercentile(out['thr' + key + '_qm'], 10):.1f}-"
              f"{np.nanpercentile(out['thr' + key + '_qm'], 90):.1f})")


if __name__ == "__main__":
    main()
