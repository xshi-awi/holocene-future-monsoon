#!/usr/bin/env python3
import json, sys
import numpy as np
import nam_common as N
E = N.E
ROOT = N.HERE.parent.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import HoloReader, zw08, region_box, W2D, wmedian, NY, NX

REF = ROOT / "data_unified" / "ref"
_reader = None


def read_clim(y0, y1):
    global _reader
    _reader = _reader or HoloReader()
    s = np.zeros((365, NY, NX), "f8"); n = 0
    for y in range(y0, y1 + 1):
        a = _reader.read(y)
        if a is None:
            continue
        s += a; n += 1
    return (s / n).astype("f4"), n


def main(check=True):
    mk = np.load(REF / "masks.npz"); rf = np.load(REF / "ref_fields.npz")
    c = region_box("NAM") & mk["primary"] & mk["b17ok"]
    out = {}
    for w, (src, y0, y1) in E.WIN.items():
        if src != "holo":
            continue
        f = REF / f"clim_{w}.npy"
        if f.exists():
            clim, n, how = np.load(f), y1 - y0 + 1 - int(y0 <= 1502 <= y1), f"data_unified/ref/clim_{w}.npy"
        else:
            clim, n = read_clim(y0, y1); how = f"HoloReader my{y0}-{y1}"
        on, wd = zw08(clim)
        if f"zwon_{w}" in rf:
            assert np.array_equal(on, rf[f"zwon_{w}"], equal_nan=True) and \
                np.array_equal(wd, rf[f"zwwd_{w}"], equal_nan=True), w
        o, d = wmedian(on[c], W2D[c]), wmedian(wd[c], W2D[c])
        out[w] = dict(on=o, wd=d, len=d - o, n_years=int(n), n_cells=int(c.sum()), clim_source=how)
        print(w, out[w], flush=True)
    if check:
        clim, n = read_clim(*E.WIN["ka75"][1:])
        assert n == 101 and np.array_equal(clim, np.load(REF / "clim_ka75.npy")), "ka75 re-read differs from ref"
        print("check: HoloReader ka75 window climatology == data_unified/ref/clim_ka75.npy (bitwise)")
    json.dump(out, open(N.HERE / "r3_windows.json", "w"), indent=1)


if __name__ == "__main__":
    main(check="--nocheck" not in sys.argv)
