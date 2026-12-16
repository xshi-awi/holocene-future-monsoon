import os
from pathlib import Path
import numpy as np
import netCDF4

ROOT = Path(__file__).resolve().parent.parent
PR_SOURCE = os.environ.get("ET_PR_SOURCE", "zenodo")
PR_DIR = Path(os.environ.get("ET_PR_DIR", str(ROOT / "data_zenodo")))
HOLO_FILE = ROOT / "data" / "aprt_daily_1500-9800.nc"
HOLO_MON_FILE = Path(os.path.expandvars("$ET_HOLO_ECHAM_DIR/aprt_mergetime.nc"))
SSP_DIR = ROOT / "data_unified" / "ssp"
SSP_MON_DIR = ROOT / "data_ens" / "mon"
FILL = np.float32(1e20)
F_HOLO = 86400.0 / 2.628e6
MY_CE = 7850
JUL1 = 181

REF = {
    "ka80": ("holo", 1750, 1850),
    "ka75": ("holo", 2150, 2250),
    "ka0": ("holo", 9701, 9800),
    "recent": ("hist", 1985, 2014),
    "fut245": ("ssp245", 2070, 2099),
    "fut585": ("ssp585", 2070, 2099),
}
ADJUST_YEARS = (1951, 1952)

REGIONS = {
    "SAS": (5, 30, 60, 105), "EAS": (20, 45, 105, 140), "WNP": (5, 20, 105, 150),
    "NAF": (0, 20, 330, 30), "NAM": (5, 30, 240, 300),
    "SAM": (-30, 0, 270, 330), "SAF": (-30, 0, 10, 50), "AUS": (-20, 0, 100, 160),
}
NH_REG = ["SAS", "EAS", "WNP", "NAF", "NAM"]
SH_REG = ["SAM", "SAF", "AUS"]


def grid():
    f = PR_DIR / "pr_day_AWIESM2_holocene_1000-0BP.nc" if PR_SOURCE == "zenodo" else HOLO_FILE
    with netCDF4.Dataset(f) as ds:
        return ds["lat"][:].data.astype("f8"), ds["lon"][:].data.astype("f8")


LAT, LON = grid()
NY, NX = len(LAT), len(LON)
W2D = np.repeat(np.cos(np.deg2rad(LAT))[:, None], NX, 1)
SH2D = np.repeat((LAT < 0)[:, None], NX, 1)
FRAME_OFF = np.where(SH2D, JUL1, 0)


def region_box(name):
    a, b, c, d = REGIONS[name]
    latm = (LAT >= a) & (LAT < b)
    lonm = ((LON >= c) | (LON < d)) if c > d else ((LON >= c) & (LON < d))
    return latm[:, None] & lonm[None, :]


class RawHoloReader:

    def __init__(self):
        self.ds = netCDF4.Dataset(HOLO_FILE)
        self.var = self.ds["aprt"]
        self.idx = {}
        i = 0
        for yr in range(1500, 9801):
            if yr == 1502:
                continue
            leap = (yr % 4 == 0 and yr % 100 != 0) or yr % 400 == 0
            n = 366 if leap else 365
            keep = np.ones(n, bool)
            if leap:
                keep[59] = False
            self.idx[yr] = (i, i + n, keep)
            i += n
        if i != self.ds.dimensions["time"].size:
            raise RuntimeError(f"time index {i} != file {self.ds.dimensions['time'].size}")

    def check_time_index(self, n=40, seed=0):
        t = self.ds["time"]
        rng = np.random.default_rng(seed)
        yrs = list(rng.choice(list(self.idx), n)) + [1500, 1501, 1503, 9800]
        for yr in yrs:
            i0, i1, keep = self.idx[int(yr)]
            for j, want in ((i0, int(yr) * 10000 + 101), (i1 - 1, int(yr) * 10000 + 1231)):
                got = int(np.floor(t[j]))
                if got != want:
                    raise RuntimeError(f"record {j}: {got} != {want}")
            if not keep.all():
                got = int(np.floor(t[i0 + 59]))
                if got != int(yr) * 10000 + 229:
                    raise RuntimeError(f"leap {yr}: {got}")
        return True

    def years(self):
        return range(1500, 9801)

    def read(self, yr):
        if yr not in self.idx:
            return None
        i0, i1, keep = self.idx[yr]
        a = self.var[i0:i1].data.astype("f4")[keep] * np.float32(F_HOLO)
        if a.shape[0] != 365:
            raise RuntimeError(f"my{yr}: {a.shape[0]} days after leap removal")
        return a


class RawSSPReader:

    def __init__(self, scn, holo=None):
        self.scn = scn
        self.holo = holo or RawHoloReader()

    def years(self):
        return range(1949, 2101)

    def read(self, yr):
        if yr <= 1950:
            return self.holo.read(yr + MY_CE)
        exp = "eh2pi_hist" if yr <= 2014 else f"eh2pi_{self.scn}"
        f = SSP_DIR / f"aprt_{exp}_{yr}.nc"
        with netCDF4.Dataset(f) as ds:
            a = ds["aprt"][:].data.astype("f4")
            md = np.floor(ds["time"][:].data).astype(np.int64) % 10000
        a = a[md != 229]
        if a.shape[0] == 364 and yr == 2100:
            a = np.concatenate([a, a[-1:]], 0)
        if a.shape[0] != 365:
            raise RuntimeError(f"{exp} {yr}: {a.shape[0]} days")
        return a


def _record_days(t, origin):
    d = np.datetime64(origin) + np.floor(t).astype("i8").astype("timedelta64[D]")
    yr = d.astype("datetime64[Y]").astype(int) + 1970
    leap = (d - d.astype("datetime64[M]")).astype(int) == 28
    leap &= d.astype("datetime64[M]").astype(int) % 12 == 1
    return yr, leap


def _record_index(files, origin):
    idx = {}
    for f in files:
        ds = netCDF4.Dataset(f)
        ds.set_auto_mask(False)
        ds["pr"].set_var_chunk_cache(size=560 * 2 ** 20, nelems=2003, preemption=0.75)
        yr, leap = _record_days(ds["time"][:], origin)
        for y in np.unique(yr):
            sel = np.flatnonzero(yr == y)
            idx[int(y)] = (ds, int(sel[0]), int(sel[-1]) + 1, ~leap[sel])
    return idx


def _record_read(entry):
    ds, i0, i1, keep = entry
    a = ds["pr"][i0:i1][keep]
    return np.where(a == FILL, np.float32(np.nan), a)


class RecordHoloReader:

    def __init__(self):
        files = sorted(PR_DIR.glob("pr_day_AWIESM2_holocene_*BP.nc"))
        if len(files) != 9:
            raise RuntimeError(f"expected 9 Holocene files in {PR_DIR}, found {len(files)}")
        self.idx = _record_index(files, "1500-01-01")
        if sorted(self.idx) != [y for y in range(1500, 9801) if y != 1502]:
            raise RuntimeError("Holocene record files do not cover model years 1500-9800 without 1502")

    def years(self):
        return range(1500, 9801)

    def read(self, yr):
        if yr not in self.idx:
            return None
        a = _record_read(self.idx[yr])
        if a.shape[0] != 365:
            raise RuntimeError(f"my{yr}: {a.shape[0]} days after leap removal")
        return a


class RecordSSPReader:

    def __init__(self, scn, holo=None):
        self.scn = scn
        self.holo = holo or RecordHoloReader()
        files = [PR_DIR / "pr_day_AWIESM2_historical_1951-2014.nc", PR_DIR / f"pr_day_AWIESM2_{scn}_2015-2100.nc"]
        self.idx = _record_index(files, "1951-01-01")

    def years(self):
        return range(1949, 2101)

    def read(self, yr):
        if yr <= 1950:
            return self.holo.read(yr + MY_CE)
        a = _record_read(self.idx[yr])
        if a.shape[0] == 364 and yr == 2100:
            a = np.concatenate([a, a[-1:]], 0)
        if a.shape[0] != 365:
            raise RuntimeError(f"{self.scn} {yr}: {a.shape[0]} days")
        return a


HoloReader = RecordHoloReader if PR_SOURCE == "zenodo" else RawHoloReader
SSPReader = RecordSSPReader if PR_SOURCE == "zenodo" else RawSSPReader


class HoloMonthly:

    def __init__(self, factor=F_HOLO):
        if PR_SOURCE == "zenodo":
            self.ds = netCDF4.Dataset(PR_DIR / "pr_mon_AWIESM2_holocene_8300-0BP.nc")
            self.ds.set_auto_mask(False)
            self.var, self.factor = self.ds["pr"], None
            d = np.datetime64("1500-01-01") + np.floor(self.ds["time"][:]).astype("i8").astype("timedelta64[D]")
            m = d.astype("datetime64[M]").astype(int)
            self.ym = (m // 12 + 1970) * 100 + m % 12 + 1
        else:
            self.ds = netCDF4.Dataset(HOLO_MON_FILE)
            self.var, self.factor = self.ds["aprt"], factor
            self.ym = np.floor(self.ds["time"][:].data).astype(np.int64) // 100
        self.lat = np.asarray(self.ds["lat"][:], "f8")

    def read(self, i0, i1):
        a = np.ma.getdata(self.var[i0:i1]).astype("f8")
        if self.factor is None:
            return np.where(a == np.float64(FILL), np.nan, a)
        return a * self.factor


def ssp_monthly(exp, yr):
    if PR_SOURCE == "zenodo":
        name = {"eh2pi_hist": "historical_1951-2014"}.get(exp, exp.replace("eh2pi_", "") + "_2015-2100")
        with netCDF4.Dataset(PR_DIR / f"pr_mon_AWIESM2_{name}.nc") as ds:
            ds.set_auto_mask(False)
            d = np.datetime64("1951-01-01") + np.floor(ds["time"][:]).astype("i8").astype("timedelta64[D]")
            m = d.astype("datetime64[M]").astype(int)
            sel = np.flatnonzero(m // 12 + 1970 == yr)
            if not np.array_equal(m[sel] % 12 + 1, np.arange(1, 13)):
                raise RuntimeError(f"{exp} {yr}: months {m[sel] % 12 + 1}")
            a = ds["pr"][sel[0]:sel[-1] + 1].astype("f8")
        return np.where(a == np.float64(FILL), np.nan, a)
    with netCDF4.Dataset(SSP_MON_DIR / f"{exp}_{yr}.nc") as ds:
        t = np.floor(ds["time"][:].data).astype(np.int64)
        if not (np.all(t // 10000 == yr) and np.array_equal((t // 100) % 100, np.arange(1, 13))):
            raise RuntimeError(f"{exp}_{yr}: months {(t // 100) % 100}")
        return (ds["aprl"][:].data.astype("f8") + ds["aprc"][:].data.astype("f8")) * 86400.0


def wmedian(vals, w):
    ok = np.isfinite(vals)
    if ok.sum() == 0:
        return np.nan
    v, ww = vals[ok], w[ok]
    o = np.argsort(v)
    c = np.cumsum(ww[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def wd_domain(clim):
    d = np.arange(365)
    mjjas = (d >= 120) & (d < 273)
    ndjfm = (d >= 304) | (d < 90)
    pm, pn = clim[mjjas].mean(0), clim[ndjfm].mean(0)
    ps = np.where(SH2D, pn, pm); pw = np.where(SH2D, pm, pn)
    tot = clim.sum(0)
    ssum = np.where(SH2D, clim[ndjfm].sum(0), clim[mjjas].sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = ssum / tot
    return ((ps - pw) > 2.0) & (frac > 0.55), ps, pw


def harmonics(clim):
    c = np.fft.rfft(clim.astype("f8"), axis=0)
    a1 = 2 * np.abs(c[1]) / 365.0
    a2 = 2 * np.abs(c[2]) / 365.0
    dmax = (-np.angle(c[1]) * 365.0 / (2 * np.pi)) % 365.0
    var = clim.var(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ve = 0.5 * a1 ** 2 / var
        ratio = a2 / a1
    return dmax, ve, ratio


def zw08(clim, nharm=12, thr=5.0):
    pent = clim[:365].reshape(73, 5, NY, NX).mean(1)
    c = np.fft.rfft(pent.astype("f8"), axis=0); c[nharm + 1:] = 0
    r = np.fft.irfft(c, n=73, axis=0)
    rjan, rjul = r[0:6].mean(0), r[36:42].mean(0)
    rf = np.where(SH2D[None], np.roll(r, -36, axis=0), r)
    rr = rf - np.where(SH2D, rjul, rjan)[None]
    wet = rr >= thr
    has = wet.any(0)
    on = wet.argmax(0)
    peak = rf.argmax(0)
    p = np.arange(73)[:, None, None]
    after = (p > peak[None]) & ~wet
    wd = after.argmax(0)
    ond = np.where(has, on * 5 + 2, np.nan)
    wdd = np.where(has & after.any(0), wd * 5 + 2, np.nan)
    return ond.astype("f4"), wdd.astype("f4")
