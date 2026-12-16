#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, netCDF4 as nc
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import HoloReader, SSPReader, LAT, LON, W2D

BOX = {
    "SAS": (0, 35, 55, 100), "EAS": (15, 50, 100, 145), "WNP": (0, 30, 100, 180),
    "NAF": (-5, 35, -20, 40), "NAM": (5, 40, -125, -75), "SAM": (-35, 10, -82, -30),
    "SAF": (-35, 0, 8, 52), "AUS": (-25, 0, 100, 160)}
lo = np.where(LON > 180, LON - 360, LON)
with nc.Dataset(ROOT / "data_regdef/slm_t63.nc") as d:
    v = [x for x in d.variables if d.variables[x].ndim >= 2][-1]; slm = np.ma.getdata(np.squeeze(d[v][:])) > 0.5
mk = np.load(ROOT / "data_unified/ref/masks.npz"); rd = np.load(ROOT / "data_regdef/masks_regdef.npz")


def cells(reg):
    a, b, c, e = BOX[reg]
    m = ((LAT >= a) & (LAT <= b))[:, None] & ((lo >= c) & (lo <= e))[None, :]
    iy, ix = np.nonzero(m)
    regdef = rd["naf_cells"] if reg == "NAF" else rd[reg]
    return dict(lat=LAT[iy], lon=lo[ix], iy=iy, ix=ix, land=slm[iy, ix], primary=mk["primary"][iy, ix],
                regdef=regdef[iy, ix], b17ok=mk["b17ok"][iy, ix], w=W2D[iy, ix])


if __name__ == "__main__":
    if sys.argv[1] == "holo":
        R = HoloReader(); years = list(range(1500, 9801)); src = "holo"
    else:
        R = SSPReader(sys.argv[2]); years = list(range(1949, 2101)); src = f"fut_{sys.argv[2]}"
    C = {r: cells(r) for r in BOX}
    for r, c in C.items():
        np.savez(HERE / f"cells_{r}.npz", **c)
    np.save(HERE / f"years_{src}.npy", np.array(years))
    out = {r: np.lib.format.open_memmap(HERE / f"grid_{r}_{src}.npy", "w+", np.float16,
                                        (len(years), 365, len(c["iy"]))) for r, c in C.items()}
    for i, y in enumerate(years):
        a = R.read(y)
        for r, c in C.items():
            out[r][i] = np.nan if a is None else a[:, c["iy"], c["ix"]].astype(np.float16)
        if i % 500 == 0:
            print(y, flush=True)
    for r in out:
        out[r].flush()
    print("done", {r: out[r].shape for r in out}, flush=True)
