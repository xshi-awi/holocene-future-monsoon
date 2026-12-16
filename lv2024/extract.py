#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import netCDF4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified")); sys.path.insert(0, str(ROOT / "data_regdef"))
import unified as U
import orbit

REGS = ["NAM", "NAF", "SAS", "EAS", "SAM", "SAF", "AUS", "NH", "SH"]
MDAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MSTART = np.concatenate([[0], np.cumsum(MDAYS)[:-1]])

with netCDF4.Dataset(ROOT / "data_regdef/slm_t63.nc") as d:
    LAND = np.squeeze(np.ma.getdata(d["var172"][:])) > 0.5


def lv_domain(clim):
    d = np.arange(365)
    mjjas = (d >= 120) & (d < 273)
    ndjfm = (d >= 304) | (d < 90)
    s_nh, s_sh = clim[mjjas].sum(0), clim[ndjfm].sum(0)
    summer = np.where(U.SH2D, s_sh, s_nh); winter = np.where(U.SH2D, s_nh, s_sh)
    tot = clim.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = summer / tot
    lat = U.LAT[:, None] + 0 * U.LON[None, :]
    return (summer - winter > 300.0) & (frac > 0.55) & LAND & (lat >= -40) & (lat <= 45)


def region_masks(dom):
    lat = U.LAT[:, None] + 0 * U.LON[None, :]
    lon = 0 * U.LAT[:, None] + U.LON[None, :]
    nh, sh = lat > 0, lat < 0
    amer = (lon >= 180) & (lon < 330)
    afr = (lon >= 330) | (lon < 60)
    asia = (lon >= 60) & (lon < 180)
    eas = asia & (lon >= 100) & (lat >= 20)
    m = {"NAM": nh & amer, "NAF": nh & afr, "SAS": nh & asia & ~eas, "EAS": nh & eas,
         "SAM": sh & amer, "SAF": sh & afr, "AUS": sh & asia, "NH": nh, "SH": sh}
    return {k: v & dom for k, v in m.items()}


MASKS = {}
for key in ("ka0", "recent"):
    clim = np.load(ROOT / f"data_unified/ref/clim_{key}.npy")
    MASKS[key] = region_masks(lv_domain(clim))
W = {mk: np.stack([U.W2D * MASKS[mk][r] for r in REGS], -1) for mk in MASKS}
WN = {mk: W[mk] / W[mk].sum((0, 1)) for mk in MASKS}
WF = {mk: WN[mk].reshape(-1, len(REGS)) for mk in MASKS}
NZ = {mk: WF[mk].any(1) for mk in MASKS}


def regional(a):
    flat = a.reshape(365, -1)
    return {mk: flat[:, NZ[mk]] @ WF[mk][NZ[mk]] for mk in MASKS}


def monthly(d):
    return np.stack([d[s:s + n].mean(0) for s, n in zip(MSTART, MDAYS)], 0)


def collect(reader, years, ssp):
    out = {mk: [] for mk in MASKS}
    for y in years:
        a = reader.read(y)
        for mk, v in regional(a).items():
            out[mk].append(v)
    res = {"years": np.array(list(years)), "ve": np.array([orbit.ve(int(y), ssp) for y in years])}
    for mk in MASKS:
        dd = np.array(out[mk], "f4")
        res[f"{mk}_daily"] = dd
        res[f"{mk}_mon"] = np.stack([monthly(x) for x in dd], 0).astype("f4")
    return res


if __name__ == "__main__":
    holo = U.HoloReader()
    store = {}
    yrs = list(range(2150, 2251)) + list(range(9701, 9801))
    for k, v in collect(holo, yrs, False).items():
        store[f"holo_{k}"] = v
    for scn in ("ssp585", "ssp245"):
        rd = U.SSPReader(scn, holo)
        yrs = range(1953, 2100) if scn == "ssp585" else range(2015, 2100)
        for k, v in collect(rd, yrs, True).items():
            store[f"{scn}_{k}"] = v
        print(scn, "done", flush=True)
    for mk in MASKS:
        for r in REGS:
            store[f"cells_{mk}_{r}"] = np.array(MASKS[mk][r].sum())
        store[f"mask_{mk}"] = np.stack([MASKS[mk][r] for r in REGS], 0)
    store["regs"] = np.array(REGS)
    np.savez_compressed(HERE / "series.npz", **store)
    for mk in MASKS:
        print(mk, {r: int(MASKS[mk][r].sum()) for r in REGS})
