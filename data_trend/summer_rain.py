#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import SH2D, W2D, NY, NX, LAT, HoloMonthly, ssp_monthly

F_HOLO = 1.0 / 30.41667
ML = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], "f8")
NH_M = [4, 5, 6, 7, 8]
SH_M0 = [10, 11]
SH_M1 = [0, 1, 2]
mk = np.load(ROOT / "data_unified" / "ref" / "masks.npz")
DOM = mk["primary"]


def season(cur, nxt):
    nh = np.tensordot(ML[NH_M], cur[NH_M], 1) / ML[NH_M].sum()
    if nxt is None:
        sh = np.full((NY, NX), np.nan)
    else:
        w = np.concatenate([ML[SH_M0], ML[SH_M1]])
        sh = (np.tensordot(ML[SH_M0], cur[SH_M0], 1) + np.tensordot(ML[SH_M1], nxt[SH_M1], 1)) / w.sum()
    return np.where(SH2D, sh, nh)


def holo():
    M = HoloMonthly(F_HOLO)
    yr, mo = M.ym // 100, M.ym % 100
    want_y = np.repeat([y for y in range(1500, 9801) if y != 1502], 12)
    want_m = np.tile(np.arange(1, 13), 8300)
    if not (np.array_equal(yr, want_y) and np.array_equal(mo, want_m)):
        raise RuntimeError("monthly time axis is not 1500-01..9800-12 without 1502")
    if not np.allclose(M.lat, LAT):
        raise RuntimeError("latitude mismatch")
    rec = {y: i for i, y in enumerate(sorted(set(yr.tolist())))}
    years = np.arange(1500, 9801)
    out = np.full((len(years), NY, NX), np.nan, "f4")
    for y0 in range(1500, 9801, 100):
        ys = [y for y in range(y0, min(y0 + 101, 9801)) if y in rec]
        i0, i1 = rec[ys[0]] * 12, (rec[ys[-1]] + 1) * 12
        a = M.read(i0, i1).reshape(-1, 12, NY, NX)
        blk = dict(zip(ys, a))
        for y in range(y0, min(y0 + 100, 9801)):
            if y in blk:
                out[y - 1500] = season(blk[y], blk.get(y + 1))
        print("holo", y0, flush=True)
    return years, out


def fut(scn):
    years = np.arange(1951, 2101)
    mon = {}
    for y in years:
        exp = "eh2pi_hist" if y <= 2014 else f"eh2pi_{scn}"
        mon[y] = ssp_monthly(exp, y)
    out = np.stack([season(mon[y], mon.get(y + 1)) for y in years]).astype("f4")
    return years, out


def clim_season(clim):
    d = np.arange(365)
    nh = clim[(d >= 120) & (d < 273)].mean(0)
    sh = clim[(d >= 304) | (d < 90)].mean(0)
    return np.where(SH2D, sh, nh)


def check(name, field, clim_key):
    ref = clim_season(np.load(ROOT / "data_unified" / "ref" / f"clim_{clim_key}.npy").astype("f8"))
    w = W2D[DOM]
    a, b = field[DOM], ref[DOM]
    ok = np.isfinite(a)
    rel = (a[ok] - b[ok]) / b[ok]
    print(f"check {name} vs clim_{clim_key}: domain mean {np.sum(a[ok] * w[ok]) / w[ok].sum():.4f} vs "
          f"{np.sum(b[ok] * w[ok]) / w[ok].sum():.4f} mm/day; cell rel. diff median {np.median(rel):+.4f}, "
          f"|max| {np.abs(rel).max():.4f}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1:] or ["holo", "ssp585", "ssp245"]
    if "holo" in what:
        years, r = holo()
        np.savez_compressed(HERE / "summer_holo.npz", years=years, rain=r.astype("f2"))
        s = (years >= 9701) & (years <= 9800)
        check("holo 0 ka", np.nanmean(r[s], 0), "ka0")
        s = (years >= 2150) & (years <= 2250)
        check("holo 7.5 ka", np.nanmean(r[s], 0), "ka75")
    for scn in [s for s in what if s.startswith("ssp")]:
        years, r = fut(scn)
        np.savez_compressed(HERE / f"summer_fut_{scn}.npz", years=years, rain=r.astype("f2"))
        s = (years >= 1985) & (years <= 2014)
        check(f"{scn} recent", r[s].mean(0), "recent")
        s = (years >= 2070) & (years <= 2099)
        check(f"{scn} 2070-2099", r[s].mean(0), "fut585" if scn == "ssp585" else "fut245")
