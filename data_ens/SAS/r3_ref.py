#!/usr/bin/env python3
import sys
import numpy as np
from sascommon import E, ROOT, HERE
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import HoloReader, zw08, NY, NX

h = HoloReader(); out = {}
rf = np.load(ROOT / "data_unified/ref/ref_fields.npz")
for w in [k for k, (src, _, _) in E.WIN.items() if src == "holo"]:
    s, y0, y1 = E.WIN[w]
    acc = np.zeros((365, NY, NX), "f8"); n = 0
    for y in range(y0, y1 + 1):
        a = h.read(y)
        if a is None:
            continue
        acc += a; n += 1
    clim = (acc / n).astype("f4")
    on, wd = zw08(clim)
    out[f"zwon_{w}"], out[f"zwwd_{w}"] = on, wd
    if f"zwon_{w}" in rf.files:
        for k in ("zwon", "zwwd"):
            a, b = out[f"{k}_{w}"], rf[f"{k}_{w}"]
            same = np.array_equal(a, b, equal_nan=True)
            print(w, k, "identical to ref_fields:", same, "n diff", int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum()))
            assert same
    print(w, y0, y1, "years", n, flush=True)
np.savez_compressed(HERE / "r3_ref_fields.npz", **out)
