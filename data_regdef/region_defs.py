#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified")); sys.path.insert(0, str(HERE))
from unified import LAT, W2D, wmedian
import orbit
from naf_itcz import eof_lat, band_at, onset_withdrawal, variants, run10, VE_SLICE

NAF_FIXED = (1951, 2100)
NAF_FIXED_FUT = (2015, 2100)

MK = np.load(HERE / "masks_regdef.npz"); RF = np.load(ROOT / "data_unified/ref/ref_fields.npz")
WTS = {k: W2D[MK[k]] for k in ("EAS", "WNP", "NAM", "SAF")}
A2A1 = {k: RF["a2a1_ka0"][MK[k]] for k in ("NAM", "SAF")}


def moving(arr, years, W, excl):
    a = np.array(arr, "f8"); ok = np.isfinite(a) & ~np.isin(years, list(excl)).reshape((-1,) + (1,) * (a.ndim - 1))
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(np.where(ok, a, 0), 0)])
    cn = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(ok, 0)])
    lo = np.searchsorted(years, years - W); hi = np.searchsorted(years, years + W, side="right")
    with np.errstate(invalid="ignore"):
        return (cs[hi] - cs[lo]) / (cn[hi] - cn[lo])


def cumanom(F, pbar, last_ok):
    C = np.cumsum(F - pbar[:, None], 1)
    on = np.argmin(C[:, :last_ok], 1) + 1
    wd = np.array([o + np.argmax(c[o:]) for o, c in zip(on, C)])
    bad = ~np.isfinite(F).all(1) | ~np.isfinite(pbar)
    return np.where(bad, np.nan, on), np.where(bad, np.nan, wd)


def wl02_window(Pc, wts):
    f = np.fft.rfft(Pc, axis=-2); f[..., 13:, :] = 0
    r = np.fft.irfft(f, 73, axis=-2)
    rr = r - r[..., 0:6, :].mean(-2, keepdims=True)
    wet = rr >= 5.0; has = wet.any(-2)
    on = np.where(has, wet.argmax(-2) * 5 + 2, np.nan)
    peak = r.argmax(-2)
    p = np.arange(73).reshape((1,) * (r.ndim - 2) + (73, 1))
    after = (p > np.expand_dims(peak, -2)) & ~wet
    wd = np.where(has & after.any(-2), after.argmax(-2) * 5 + 2, np.nan)
    if on.ndim == 1:
        return wmedian(on, wts), wmedian(wd, wts)
    return (np.array([wmedian(o, wts) for o in on]), np.array([wmedian(x, wts) for x in wd]))


def wl02(P, years, W, excl, wts):
    Pc = moving(P, years, W, excl)
    return wl02_window(Pc, wts)


def dunning(D, years, W, excl, wts, a2a1):
    ny, _, nc = D.shape
    ok_cell = ~(a2a1 > 1.0)
    clim = np.empty((ny, 365, nc), "f4")
    for c0 in range(0, nc, 20):
        clim[:, :, c0:c0 + 20] = moving(D[:, :, c0:c0 + 20], years, W, excl)
    on_r, wd_r = np.full(ny, np.nan), np.full(ny, np.nan)
    for i in range(ny):
        if i == 0 or i == ny - 1 or not np.isfinite(D[i - 1:i + 2]).all():
            continue
        st = np.concatenate([D[i - 1], D[i], D[i + 1]], 0)
        cl = clim[i]; pb = cl.mean(0)
        Cc = np.cumsum(cl - pb, 0); ds = Cc.argmin(0); de = Cc.argmax(0); de = np.where(de <= ds, de + 365, de)
        ons, wds = np.full(nc, np.nan), np.full(nc, np.nan)
        for c in np.where(ok_cell)[0]:
            s = 365 + ds[c] - 50; e = min(365 + de[c] + 50, 1095)
            A = np.cumsum(st[s:e, c] - pb[c]); k1 = int(A.argmin()); k2 = k1 + int(A[k1:].argmax())
            ons[c] = s + k1 + 1 - 365; wds[c] = s + k2 - 365
        on_r[i] = wmedian(ons, wts); wd_r[i] = wmedian(wds, wts)
    return on_r, wd_r


def naf(rows, field, years, W, excl, src):
    wlat, wland = MK["wam_lat"], MK["wam_land"]
    alt = {}
    if src == "holo":
        latc = pd.read_csv(ROOT / "event82/itcz_lat_continuous.csv").set_index("cent")["lat_cont"]
        lat_y = np.array([latc[min(y // 100 * 100, 9700)] for y in years])
    else:
        def fixed(a, b):
            sel = (years >= a) & (years <= b) & np.isfinite(field).all((1, 2))
            return eof_lat(field[sel].mean(0), wlat, wland)[0]
        lat_y = np.full(len(years), fixed(*NAF_FIXED))
        alt["f15"] = np.full(len(years), fixed(*NAF_FIXED_FUT))
        clim = moving(field, years, W, excl)
        alt["mov"] = np.array([eof_lat(clim[i], wlat, wland)[0] if np.isfinite(clim[i]).all() else np.nan
                               for i in range(len(years))])
        print(src, "NAF fixed latitude", round(lat_y[0], 3), "(2015-2100:", round(alt["f15"][0], 3), ")")
    on, wd = np.full(len(years), np.nan), np.full(len(years), np.nan)
    var = []
    for i in range(len(years)):
        if np.isfinite(lat_y[i]) and np.isfinite(rows[i]).all():
            pr = band_at(rows[i], wlat, lat_y[i])
            on[i], wd[i] = onset_withdrawal(pr)
            v = orbit.ve(int(years[i]), src != "holo"); sh = int(np.round(v - VE_SLICE))
            onv, wdv, onp, wdp = variants(pr, sh)
            rec = dict(year=int(years[i]), itcz_lat=lat_y[i], ve=v, ve_shift=sh, on_U=on[i], wd_U=wd[i],
                       on_Uve=onv, wd_Uve=wdv, on_P=onp, wd_P=wdp)
            for k, la in alt.items():
                rec[f"lat_{k}"] = la[i]
                rec[f"on_U{k}"], rec[f"wd_U{k}"] = (onset_withdrawal(band_at(rows[i], wlat, la[i]))
                                                    if np.isfinite(la[i]) else (np.nan, np.nan))
            var.append(rec)
    V = pd.DataFrame(var)
    for c in ("U", "Uve", "P") + tuple(f"U{k}" for k in alt):
        V[f"on_{c}_dVE"] = V[f"on_{c}"] - V.ve; V[f"wd_{c}_dVE"] = V[f"wd_{c}"] - V.ve
    V.to_csv(HERE / f"naf_variants_{src}.csv", index=False, float_format="%.3f")
    return on, wd, lat_y


def run(src):
    z = np.load(HERE / f"ext_{src}.npz"); years = z["years"]
    W, excl = (50, set()) if src == "holo" else (15, {1951, 1952, 2100})
    ssp = src != "holo"
    out = {}
    S = z["SAS"]; out["SAS"] = cumanom(S, moving(S.mean(1), years, W, excl), 273)
    for r in ("SAM", "AUS"):
        S = z[r]; nxt = np.vstack([S[1:], np.full((1, 365), np.nan)])
        F = np.hstack([S[:, 181:], nxt[:, :181]])
        on, wd = cumanom(F, moving(S.mean(1), years, W, excl), 274)
        out[r] = (on + 181, wd + 181)
    for r in ("EAS", "WNP"):
        out[r] = wl02(z[r], years, W, excl, WTS[r])
    for r in ("NAM", "SAF"):
        out[r] = dunning(z[r], years, W, excl, WTS[r], A2A1[r])
    on, wd, lat_y = naf(z["NAFrow"], z["NAFfield"] if ssp else None, years, W, excl, src)
    out["NAF"] = (on, wd)
    rows = []
    for r, (on, wd) in out.items():
        for i, y in enumerate(years):
            row = dict(year=int(y), region=r, on_cal=on[i], wd_cal=wd[i])
            v = orbit.ve(int(y), ssp)
            for k, d in (("on", on[i]), ("wd", wd[i])):
                row[f"{k}_dVE"] = d - v if np.isfinite(d) else np.nan
                if np.isfinite(d):
                    lam = orbit.solar_longitude(d, int(y), ssp)
                    row[f"{k}_lam"] = lam + 360 * np.round(((d - v) * 360 / orbit.YL - lam) / 360)
                else:
                    row[f"{k}_lam"] = np.nan
            if r == "NAF":
                row["itcz_lat"] = lat_y[i]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / f"regdef_annual_{src}.csv", index=False, float_format="%.3f")
    print(src, df.groupby("region")[["on_cal", "wd_cal", "on_dVE", "wd_dVE", "on_lam", "wd_lam"]].mean().round(1).to_string())


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
