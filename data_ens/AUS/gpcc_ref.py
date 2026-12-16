#!/usr/bin/env python3
import subprocess, tempfile
from pathlib import Path
import numpy as np, netCDF4 as nc
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent
G = __import__("os").path.expandvars("$ET_ICDC_ROOT/atmosphere/gpcc_full_data_reanalysis/DATA/full_data_monthly_v2018_025_{}.nc")
MDAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
with tempfile.TemporaryDirectory() as t:
    a, b = f"{t}/box.nc", f"{t}/t63.nc"
    files = [G.format(y) for y in range(1901, 1951)]
    subprocess.run(["cdo", "-s", "-O", "ymonmean", "-sellonlatbox,95,165,-30,5", "-selvar,precip", "-mergetime"]
                   + files + [a], check=True)
    subprocess.run(["cdo", "-s", "-O", f"remapcon,{ROOT}/data_regdef/slm_t63.nc", a, b], check=True)
    with nc.Dataset(b) as d:
        p = d["precip"][:].filled(np.nan)
c = np.load(HERE.parent / "cells_AUS.npz")
clim = p[:, c["iy"], c["ix"]] / MDAYS[:, None]
np.savez(HERE / "gpcc_AUS.npz", clim=clim, period=np.array([1901, 1950]))
print("cells with obs:", np.isfinite(clim[0]).sum(), "of", clim.shape[1])
