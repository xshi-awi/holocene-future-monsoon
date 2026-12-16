#!/usr/bin/env python3
import glob
import numpy as np, pandas as pd
from sascommon import E, ROOT, HERE, CELLS, INDIA, W, wmedian

sel = INDIA & CELLS["b17ok"]
iy, ix, w = CELLS["iy"][sel], CELLS["ix"][sel], W[sel]
frames = []
for src, d in (("holo", "out_holo"), ("fut_ssp585", "out_fut_ssp585"), ("fut_ssp245", "out_fut_ssp245")):
    yrs, on, wd = [], [], []
    for f in sorted(glob.glob(str(ROOT / f"data_unified/{d}/local_*.npz"))):
        z = np.load(f)
        o = z["b17on"][:, iy, ix].astype("f8"); x = z["b17wd"][:, iy, ix].astype("f8")
        o[o < -900] = np.nan; x[x < -900] = np.nan
        yrs.append(z["years"]); on.append(wmedian(o, w)); wd.append(wmedian(x, w))
    yrs = np.concatenate(yrs); on = np.concatenate(on); wd = np.concatenate(wd)
    k = np.argsort(yrs)
    frames.append(E.annual_frame("SAS", src, "B17", yrs[k], on[k], wd[k]))
    print(src, len(yrs), "years, cells", sel.sum(), flush=True)
df = pd.concat(frames, ignore_index=True)
df.to_csv(HERE / "b17_annual.csv", index=False, float_format="%.3f")
print(df.groupby("src")[["on_dVE", "wd_dVE", "len"]].mean().round(1))
