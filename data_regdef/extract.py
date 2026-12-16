#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, netCDF4 as nc
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data_unified"))
from unified import HoloReader, SSPReader, LAT, LON, W2D, region_box
mk = np.load(HERE.parent / "data_unified/ref/masks.npz"); prim = mk["primary"]
rf = np.load(HERE.parent / "data_unified/ref/ref_fields.npz")
with nc.Dataset(HERE / "slm_t63.nc") as d:
    v = [x for x in d.variables if d.variables[x].ndim >= 2][-1]; slm = np.squeeze(d[v][:]) > 0.5
lo = np.where(LON > 180, LON - 360, LON)
def box(a, b, c, dd): return ((LAT >= a) & (LAT <= b))[:, None] & ((lo >= c) & (lo <= dd))[None, :]
c0 = np.load(HERE.parent / "data_unified/ref/clim_ka0.npy")
d = np.arange(365); mjjas = (d >= 120) & (d < 273)
summer_share = c0[mjjas].sum(0) / np.maximum(c0.sum(0), 1e-9)
M = {"SAS": box(6, 30, 68, 90) & slm & prim,
     "EAS": box(20, 45, 105, 140) & slm & prim,
     "WNP": box(10, 20, 120, 160),
     "NAM": box(15, 30, -110, -95) & slm & (summer_share > 0.55),
     "SAM": box(-20, -10, -60, -50) & slm,
     "SAF": region_box("SAF") & slm & prim,
     "AUS": box(-20, -10, 120, 150) & slm & prim}
wz = np.load(HERE.parent / "xval/wam_box_daily.npz")
wlat, wlon, wland = wz["lat"], wz["lon"], wz["land"]
li = np.array([int(np.argmin(abs(LAT - x))) for x in wlat]); lj = np.array([int(np.argmin(abs(LON - x))) for x in wlon])
naf_cells = np.zeros(LAT.shape + LON.shape, bool); naf_cells[np.ix_(li, lj)] = wland
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "holo":
        R = HoloReader(); years = list(range(1500, 9801)); tag = "holo"
    else:
        R = SSPReader(sys.argv[2]); years = list(range(1951, 2101)); tag = f"fut_{sys.argv[2]}"
    ny = len(years)
    w = {k: W2D[m] / W2D[m].sum() for k, m in M.items()}
    out = {k: np.full((ny, 365), np.nan, "f4") for k in ("SAS", "SAM", "AUS")}
    out.update({k: np.full((ny, 73, int(M[k].sum())), np.nan, "f4") for k in ("EAS", "WNP")})
    out.update({k: np.full((ny, 365, int(M[k].sum())), np.nan, "f4") for k in ("NAM", "SAF")})
    out["NAFrow"] = np.full((ny, 365, len(wlat)), np.nan, "f4")
    if mode != "holo":
        out["NAFfield"] = np.full((ny, 365, int(wland.sum())), np.nan, "f4")
    for i, y in enumerate(years):
        a = R.read(y)
        if a is None:
            continue
        for k in ("SAS", "SAM", "AUS"):
            out[k][i] = a[:, M[k]] @ w[k]
        for k in ("EAS", "WNP"):
            out[k][i] = a[:, M[k]].reshape(73, 5, -1).mean(1)
        for k in ("NAM", "SAF"):
            out[k][i] = a[:, M[k]]
        sub = a[:, li][:, :, lj]
        nl = wland.sum(1)
        out["NAFrow"][i] = np.where(nl[None] > 0, np.where(wland[None], sub, 0).sum(2) / np.maximum(nl, 1)[None], np.nan)
        if mode != "holo":
            out["NAFfield"][i] = sub[:, wland]
        if i % 500 == 0:
            print(y, flush=True)
    np.savez(HERE / f"ext_{tag}.npz", years=np.array(years), **out)
    np.savez(HERE / "masks_regdef.npz", **M, naf_cells=naf_cells, wam_lat=wlat, wam_lon=wlon, wam_land=wland,
             summer_share=summer_share)
    print("done", {k: v.shape for k, v in out.items()}, {k: int(m.sum()) for k, m in M.items()})
