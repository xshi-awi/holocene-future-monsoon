#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import netCDF4
import cftime

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import REGIONS, wmedian

POOL = Path(__import__("os").path.expandvars("$ET_CMIP6_ROOT"))
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
INV = pd.read_csv(HERE / "inventory_pr.csv")
ACT = {"midHolocene": "PMIP", "piControl": "CMIP", "historical": "CMIP", "ssp585": "ScenarioMIP"}
RUNS = {
    "MPI-ESM1-2-LR": dict(mh=[("MPI-ESM1-2-LR", "midHolocene", "r1i1p1f1")], pi=[("MPI-ESM1-2-LR", "piControl", "r1i1p1f1")],
                          hs=[("MPI-ESM1-2-LR", "historical", "r1i1p1f1"), ("MPI-ESM1-2-LR", "ssp585", "r1i1p1f1")]),
    "IPSL-CM6A-LR": dict(mh=[("IPSL-CM6A-LR", "midHolocene", "r1i1p1f1")], pi=[("IPSL-CM6A-LR", "piControl", "r1i1p1f1")],
                         hs=[("IPSL-CM6A-LR", "historical", "r1i1p1f1"), ("IPSL-CM6A-LR", "ssp585", "r1i1p1f1")]),
    "CESM2": dict(mh=[("CESM2", "midHolocene", "r1i1p1f1")], pi=[("CESM2", "piControl", "r1i1p1f1")],
                  hs=[("CESM2", "historical", "r4i1p1f1"), ("CESM2", "ssp585", "r4i1p1f1")]),
    "MRI-ESM2-0": dict(mh=[("MRI-ESM2-0", "midHolocene", "r1i1p1f1")], pi=[("MRI-ESM2-0", "piControl", "r1i1p1f1")],
                       hs=[("MRI-ESM2-0", "historical", "r1i1p1f1"), ("MRI-ESM2-0", "ssp585", "r1i1p1f1")]),
    "INM-CM4-8": dict(mh=[("INM-CM4-8", "midHolocene", "r1i1p1f1")], pi=[("INM-CM4-8", "piControl", "r1i1p1f1")],
                      hs=[("INM-CM4-8", "historical", "r1i1p1f1"), ("INM-CM4-8", "ssp585", "r1i1p1f1")]),
    "AWI-ESM-1-1-LR": dict(mh=[("AWI-ESM-1-1-LR", "midHolocene", "r1i1p1f1")], pi=[("AWI-ESM-1-1-LR", "piControl", "r1i1p1f1")]),
    "AWI-ESM-1-REcoM": dict(pi=[("AWI-ESM-1-REcoM", "piControl", "r1i1p1f1")],
                            hs=[("AWI-ESM-1-REcoM", "historical", "r1i1p1f1"), ("AWI-ESM-1-REcoM", "ssp585", "r1i1p1f1")]),
}
W_CLIM = {"mh": 50, "pi": 50, "hs": 15}
JUL1 = 181
LAT_BAND = (-30.0, 45.0)


def data_dir(src, exp, mem):
    r = INV[(INV.model == src) & (INV.experiment == exp) & (INV.member == mem) & (INV.table == "day")].iloc[0]
    return POOL / ACT[exp] / r.institution / src / exp / mem / "day" / "pr" / r.grid / r.version


class Reader:

    def __init__(self, streams):
        self.ymap = {}
        self.files = []
        for s in streams:
            for f in sorted(data_dir(*s).glob("*.nc")):
                k = len(self.files)
                self.files.append(f)
                with netCDF4.Dataset(f) as ds:
                    t = ds["time"]
                    cal = getattr(t, "calendar", "standard")
                    bn = getattr(t, "bounds", None)
                    tv = ds[bn][:].mean(1) if bn and bn in ds.variables else t[:]
                    dd = cftime.num2date(np.asarray(tv), t.units, calendar=cal, only_use_cftime_datetimes=True)
                    if k == 0:
                        lat = ds["lat"][:].astype("f8")
                        lon = ds["lon"][:].astype("f8") % 360
                        self.rows = np.where((lat >= LAT_BAND[0]) & (lat < LAT_BAND[1]))[0]
                        assert np.all(np.diff(self.rows) == 1)
                        self.lat, self.lon = lat[self.rows], lon
                yy = np.array([d.year for d in dd]); mm = np.array([d.month for d in dd]); dy = np.array([d.day for d in dd])
                for y in np.unique(yy):
                    sel = np.where((yy == y) & ~((mm == 2) & (dy == 29)))[0]
                    self.ymap.setdefault(int(y), []).append((k, sel))
        self.ymap = {y: v for y, v in self.ymap.items() if sum(len(s) for _, s in v) == 365}
        self._open = (None, None)

    def years(self):
        return sorted(self.ymap)

    def _ds(self, k):
        if self._open[0] != k:
            if self._open[1] is not None:
                self._open[1].close()
            ds = netCDF4.Dataset(self.files[k])
            ds.set_auto_maskandscale(False)
            self._open = (k, ds)
        return self._open[1]

    def read(self, y):
        if y not in self.ymap:
            return None
        parts = []
        r0, r1 = self.rows[0], self.rows[-1] + 1
        for k, sel in self.ymap[y]:
            v = self._ds(k)["pr"]
            a = v[sel[0]:sel[-1] + 1, r0:r1, :]
            parts.append(a[sel - sel[0]])
        a = np.concatenate(parts, 0).astype("f4")
        a[a > 1e10] = np.nan
        return a * np.float32(86400.0)


def wd_domain(clim, sh):
    d = np.arange(365)
    mjjas = (d >= 120) & (d < 273)
    ndjfm = (d >= 304) | (d < 90)
    pm, pn = clim[mjjas].mean(0), clim[ndjfm].mean(0)
    ps = np.where(sh, pn, pm); pw = np.where(sh, pm, pn)
    tot = clim.sum(0)
    ssum = np.where(sh, clim[ndjfm].sum(0), clim[mjjas].sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = ssum / tot
    return ((ps - pw) > 2.0) & (frac > 0.55)


def harmonics(clim):
    c = np.fft.rfft(clim.astype("f8"), axis=0)
    a1 = 2 * np.abs(c[1]) / 365.0
    a2 = 2 * np.abs(c[2]) / 365.0
    dmax = (-np.angle(c[1]) * 365.0 / (2 * np.pi)) % 365.0
    var = clim.var(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dmax, 0.5 * a1 ** 2 / var, a2 / a1


def thresholds(days):
    srt = np.sort(days, axis=0)
    N = srt.shape[0]
    nw = (days >= 1.0).sum(0)
    pos = (N - nw) + 0.95 * (nw - 1)
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, N - 1); fr = pos - lo
    lo = np.clip(lo, 0, N - 1)
    q95 = np.take_along_axis(srt, lo[None], 0)[0] * (1 - fr) + np.take_along_axis(srt, hi[None], 0)[0] * fr
    return np.where(nw >= 20, q95, np.nan).astype("f4")


def region_box(name, lat, lon):
    a, b, c, d = REGIONS[name]
    latm = (lat >= a) & (lat < b)
    lonm = ((lon >= c) | (lon < d)) if c > d else ((lon >= c) & (lon < d))
    return latm[:, None] & lonm[None, :]


def do_ref(key):
    rd = Reader(RUNS[key]["pi"])
    ys = rd.years()[-100:]
    days = np.concatenate([rd.read(y) for y in ys], 0)
    clim = days.reshape(len(ys), 365, *days.shape[1:]).mean(0)
    sh = np.repeat((rd.lat < 0)[:, None], len(rd.lon), 1)
    dom = wd_domain(clim, sh)
    dmax, ve, ratio = harmonics(clim)
    b17ok = (ve > 0.3) & ~(ratio > 1.0)
    q95 = thresholds(days)
    np.savez_compressed(OUT / f"ref_{key}.npz", lat=rd.lat, lon=rd.lon, clim=clim.astype("f4"), domain=dom,
                        b17ok=b17ok, q95wet=q95, years=np.array(ys))
    cnt = {r: int((region_box(r, rd.lat, rd.lon) & dom).sum()) for r in REGIONS}
    print(key, "ref years", ys[0], ys[-1], "domain cells", cnt, "b17ok in domain", int((dom & b17ok).sum()), flush=True)


def etccdi(F, q95):
    wet = F >= 1.0
    c = np.cumsum(F, 0, dtype="f8")
    c5 = c[4:] - np.concatenate([np.zeros((1,) + F.shape[1:]), c[:-5]], 0)
    prcp = np.where(wet, F, 0).sum(0)
    nw = wet.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(rx1day=F.max(0), rx5day=c5.max(0), prcptot=prcp, sdii=prcp / nw,
                   r95ptot=100 * np.where(wet & (F > q95), F, 0).sum(0) / prcp)
    bad = np.isnan(F).any(0)
    return {k: np.where(bad, np.nan, v) for k, v in out.items()}


def do_run(key, exp, y0, y1):
    ref = np.load(OUT / f"ref_{key}.npz")
    rd = Reader(RUNS[key][exp])
    lat, lon = rd.lat, rd.lon
    assert np.allclose(lat, ref["lat"]) and np.allclose(lon, ref["lon"])
    NY, NX = len(lat), len(lon)
    sh = np.repeat((lat < 0)[:, None], NX, 1)
    frame_off = np.where(sh, JUL1, 0)
    w2d = np.repeat(np.cos(np.deg2rad(lat))[:, None], NX, 1)
    dom, b17ok, q95 = ref["domain"], ref["b17ok"], ref["q95wet"]
    cells = {}
    for r in REGIONS:
        c = region_box(r, lat, lon) & dom
        cells[r] = (c, w2d[c], c & b17ok, w2d[c & b17ok])
    yearset = set(rd.years())
    climset = {z for z in yearset if exp != "hs" or z <= 2099}
    W = W_CLIM[exp]
    buf = {}

    def get(y):
        if y not in buf:
            a = rd.read(y) if y in yearset else None
            buf[y] = a if a is not None else np.full((365, NY, NX), np.nan, "f4")
        return buf[y]

    S = np.zeros((365, NY, NX), "f8"); inwin = set()
    DAYS = np.arange(365)[:, None, None]
    FS = 365 + frame_off
    rows = []
    todo = [y for y in range(y0, y1 + 1) if y in yearset]
    if exp == "hs":
        todo = [y for y in todo if 1851 <= y <= 1900 or 2050 <= y <= 2099]
    for i, y in enumerate(todo):
        target = {z for z in range(y - W, y + W + 1) if z in climset}
        for z in target - inwin:
            S += get(z); inwin.add(z)
        for z in inwin - target:
            S -= get(z); inwin.discard(z)
        for z in [z for z in buf if z < y - W - 2]:
            del buf[z]
        clim = (S / len(target)).astype("f4")
        pbar = clim.mean(0)
        dmax, _, _ = harmonics(clim)
        st = np.concatenate([get(y + k) for k in (-1, 0, 1, 2)], 0)
        rel_on = np.rint(((dmax + 182.5) - frame_off) % 365).astype(int) % 365
        rel_on = np.where(rel_on > 275, rel_on - 365, rel_on)
        s_on = FS + rel_on
        win = np.take_along_axis(st, s_on[None] + DAYS, 0)
        acc = np.cumsum(win - pbar[None], 0, dtype="f8")
        on = s_on + acc[:274].argmin(0) + 1 - FS
        bad_on = np.isnan(win).any(0)
        rel_wd = np.rint((dmax - frame_off) % 365).astype(int) % 365
        s_wd = FS + rel_wd
        win = np.take_along_axis(st, s_wd[None] + DAYS, 0)
        acc = np.cumsum(win - pbar[None], 0, dtype="f8")
        wd = s_wd + acc[:274].argmax(0) - FS
        bad_wd = np.isnan(win).any(0) | bad_on | (wd <= on)
        b17on = np.where(bad_on, np.nan, on).astype("f8")
        b17wd = np.where(bad_wd, np.nan, wd).astype("f8")
        e_cal, e_jul = etccdi(st[365:730], q95), etccdi(st[546:911], q95)
        ext = {k: np.where(sh, e_jul[k], e_cal[k]) for k in e_cal}
        ext["summer_pr"] = np.where(sh, st[669:820].mean(0), st[485:638].mean(0))
        for r in REGIONS:
            c, w, lc, lw = cells[r]
            row = dict(year=y, region=r, ncell=int(c.sum()), nb17=int(lc.sum()))
            for k, v in ext.items():
                vv = v[c].astype("f8"); ok = np.isfinite(vv)
                row[k] = float((vv[ok] * w[ok]).sum() / w[ok].sum()) if ok.sum() >= 0.9 * len(vv) and ok.any() else np.nan
            row["b17on"] = wmedian(b17on[lc], lw) if lc.any() else np.nan
            row["b17wd"] = wmedian(b17wd[lc], lw) if lc.any() else np.nan
            rows.append(row)
        if i % 25 == 0:
            print(key, exp, y, len(target), flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"rows_{key}_{exp}_{y0}-{y1}.csv", index=False, float_format="%.5g")
    print("DONE", key, exp, y0, y1, len(todo), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        do_ref(sys.argv[2])
    else:
        do_run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
