#!/usr/bin/env python3
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from unified import (ROOT, REF, HoloReader, SSPReader, wd_domain, harmonics, zw08, NY, NX,
                     REGIONS, region_box, W2D)

OUT = ROOT / "data_unified" / "ref"
OUT.mkdir(exist_ok=True)
holo = HoloReader()
readers = {"holo": holo, "hist": SSPReader("ssp585", holo),
           "ssp245": SSPReader("ssp245", holo), "ssp585": SSPReader("ssp585", holo)}


def window(src, y0, y1, keep_days=False):
    r = readers[src]
    s = np.zeros((365, NY, NX), "f8"); n = 0; days = []
    for y in range(y0, y1 + 1):
        a = r.read(y)
        if a is None:
            continue
        s += a; n += 1
        if keep_days:
            days.append(a)
    return (s / n).astype("f4"), n, (np.concatenate(days, 0) if keep_days else None)


def thresholds(days):
    srt = np.sort(days, axis=0)
    N = srt.shape[0]
    nw = (days >= 1.0).sum(0)
    pos = (N - nw) + 0.95 * (nw - 1)
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, N - 1); fr = pos - lo
    lo = np.clip(lo, 0, N - 1)
    q95 = (np.take_along_axis(srt, lo[None], 0)[0] * (1 - fr) + np.take_along_axis(srt, hi[None], 0)[0] * fr)
    q95 = np.where(nw >= 20, q95, np.nan).astype("f4")
    p99 = np.percentile(srt, 99, axis=0).astype("f4")
    return q95, p99


fields = {}
for key, (src, y0, y1) in REF.items():
    clim, n, days = window(src, y0, y1, keep_days=(key == "ka0"))
    np.save(OUT / f"clim_{key}.npy", clim)
    wd, ps, pw = wd_domain(clim)
    dmax, ve, ratio = harmonics(clim)
    zon, zwd = zw08(clim)
    fields.update({f"wd_{key}": wd, f"ps_{key}": ps.astype("f4"), f"pw_{key}": pw.astype("f4"),
                   f"pa_{key}": clim.mean(0), f"h1max_{key}": dmax.astype("f4"),
                   f"h1ve_{key}": ve.astype("f4"), f"a2a1_{key}": ratio.astype("f4"),
                   f"zwon_{key}": zon, f"zwwd_{key}": zwd})
    print(key, src, y0, y1, "years", n, "WD cells", int(wd.sum()), flush=True)
    if key == "ka0":
        q95, p99 = thresholds(days)
        fields["q95wet_ka0"], fields["p99all_ka0"] = q95, p99
        del days

_, _, d6190 = window("hist", 1961, 1990, keep_days=True)
fields["q95wet_6190"], fields["p99all_6190"] = thresholds(d6190)
del d6190

core = np.load(ROOT / "etccdi" / "core_mask.npz")["core"].astype(bool)
masks = {
    "primary": fields["wd_ka0"],
    "persistent": fields["wd_ka75"] & fields["wd_ka0"] & fields["wd_fut585"],
    "core": core,
}
b17ok = (fields["h1ve_ka0"] > 0.3) & ~(fields["a2a1_ka0"] > 1.0)
np.savez_compressed(OUT / "ref_fields.npz", **fields)
np.savez_compressed(OUT / "masks.npz", b17ok=b17ok, **masks)
for m, mk in masks.items():
    cnt = {r: int((region_box(r) & mk).sum()) for r in REGIONS}
    print(m, int(mk.sum()), cnt)
print("b17ok within primary:", int((b17ok & masks["primary"]).sum()), "of", int(masks["primary"].sum()))
print("ALL DONE")
