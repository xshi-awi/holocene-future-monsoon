#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import HoloReader, wd_domain, NY, NX

h = HoloReader()
rf = np.load(ROOT / "data_unified/ref/ref_fields.npz")
out = {}
for key, (y0, y1) in (("ka75", (2150, 2250)), ("ka80", (1750, 1850))):
    acc = np.zeros((365, NY, NX), "f8"); n = 0
    for y in range(y0, y1 + 1):
        a = h.read(y)
        if a is None:
            continue
        acc += a; n += 1
    clim = (acc / n).astype("f4")
    wd, ps, pw = wd_domain(clim)
    out[f"wd_{key}"] = wd
    print(key, y0, y1, "years", n, "cells", int(wd.sum()), flush=True)
same = np.array_equal(out["wd_ka75"], rf["wd_ka75"])
print("ka75 identical to ref_fields:", same)
assert same
np.savez_compressed(HERE / "wd_ka80.npz", wd_ka80=out["wd_ka80"])
print("saved", HERE / "wd_ka80.npz")
