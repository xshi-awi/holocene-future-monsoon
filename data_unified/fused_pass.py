#!/usr/bin/env python3
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from unified import (ROOT, HoloReader, SSPReader, harmonics, zw08, NY, NX, W2D, FRAME_OFF, SH2D,
                     REGIONS, region_box, wmedian)

mode = sys.argv[1]
if mode == "holo":
    reader = HoloReader()
    allyears = list(range(1500, 9801)); W = 50; excl = set()
    ya, yb = int(sys.argv[2]), int(sys.argv[3])
    OUT = ROOT / "data_unified" / "out_holo"
else:
    scn = sys.argv[2]
    reader = SSPReader(scn)
    allyears = list(range(1949, 2101)); W = 15; excl = {1949, 1950, 1951, 1952, 2100}
    ya, yb = 1951, 2100
    OUT = ROOT / "data_unified" / f"out_fut_{scn}"
OUT.mkdir(exist_ok=True)
yearset = set(allyears)

ref = np.load(ROOT / "data_unified" / "ref" / "ref_fields.npz")
mk = np.load(ROOT / "data_unified" / "ref" / "masks.npz")
Q95 = ref["q95wet_ka0"]; Q95S = ref["q95wet_6190"]
P99 = np.where(ref["p99all_ka0"] >= 1.0, ref["p99all_ka0"], np.nan)
MASKS = ["primary", "persistent", "core"]
B17OK = mk["b17ok"]
cells, lcells = {}, {}
for m in MASKS:
    for r in REGIONS:
        c = region_box(r) & mk[m]
        cells[(m, r)] = (c, W2D[c] / W2D[c].sum() if c.any() else None)
        lc = c & B17OK
        lcells[(m, r)] = (lc, W2D[lc])

buf = {}
missing = set()


def get(y):
    if y not in buf:
        a = reader.read(y) if y in yearset else None
        if a is None:
            missing.add(y)
        buf[y] = a if a is not None else np.full((365, NY, NX), np.nan, "f4")
    return buf[y]


def valid(y):
    if y not in yearset:
        return False
    get(y)
    return y not in missing


def runmax(b):
    c = np.cumsum(b, 0, dtype=np.int16)
    reset = np.maximum.accumulate(np.where(~b, c, 0), axis=0)
    return (c - reset).max(0)


def etccdi(F):
    wet = F >= 1.0
    c = np.cumsum(F, 0, dtype="f8")
    c5 = c[4:] - np.concatenate([np.zeros((1, NY, NX)), c[:-5]], 0)
    prcp = np.where(wet, F, 0).sum(0)
    nw = wet.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(rx1day=F.max(0), rx5day=c5.max(0), prcptot=prcp, sdii=prcp / nw,
                   r95ptot=100 * np.where(wet & (F > Q95), F, 0).sum(0) / prcp,
                   r95ptot_6190=100 * np.where(wet & (F > Q95S), F, 0).sum(0) / prcp,
                   p99freq=np.where(np.isnan(P99), np.nan, (F > P99).sum(0)),
                   cdd=runmax(~wet).astype("f4"))
    bad = np.isnan(F).any(0)
    return {k: np.where(bad, np.nan, v).astype("f4") for k, v in out.items()}


S = np.zeros((365, NY, NX), "f8"); inwin = set()
DAYS = np.arange(365)[:, None, None]
FS = 365 + FRAME_OFF
LOCAL = ["b17on", "b17wd", "fron", "frwd", "zwon", "zwwd"]
EXT = ["rx1day", "rx5day", "prcptot", "sdii", "r95ptot", "r95ptot_6190", "p99freq", "cdd"]

chunks = {}
for y in range(ya, yb + 1):
    c0 = (y // 100) * 100 if mode == "holo" else 1951
    if mode == "holo" and y == 9800:
        c0 = 9700
    chunks.setdefault(c0, []).append(y)

for c0, ys in chunks.items():
    if (OUT / f"rows_{c0}.csv").exists():
        print("skip", c0, flush=True); continue
    loc = {k: np.full((len(ys), NY, NX), -999, "i2") for k in LOCAL}
    ext = {k: np.full((len(ys), NY, NX), np.nan, "f2") for k in EXT}
    regd = {f"{m}_{r}": np.full((len(ys), 365), np.nan, "f4") for m in MASKS for r in REGIONS}
    gmean = np.full(len(ys), np.nan)
    rows = []
    for i, y in enumerate(ys):
        target = {z for z in range(y - W, y + W + 1) if z in yearset and z not in excl and valid(z)}
        for z in target - inwin:
            S += get(z); inwin.add(z)
        for z in inwin - target:
            S -= get(z); inwin.discard(z)
        for z in [z for z in buf if z < y - W - 2]:
            del buf[z]
        clim = (S / len(target)).astype("f4")
        pbar = clim.mean(0)
        dmax, ve, ratio = harmonics(clim)
        zon, zwd = zw08(clim)
        st = np.concatenate([get(y + k) for k in (-1, 0, 1, 2)], 0)

        rel_on = np.rint(((dmax + 182.5) - FRAME_OFF) % 365).astype(int) % 365
        rel_on = np.where(rel_on > 275, rel_on - 365, rel_on)
        s_on = FS + rel_on
        win = np.take_along_axis(st, s_on[None] + DAYS, 0)
        acc = np.cumsum(win - pbar[None], 0, dtype="f8")
        on = s_on + acc[:274].argmin(0) + 1 - FS
        bad_on = np.isnan(win).any(0)
        rel_wd = np.rint((dmax - FRAME_OFF) % 365).astype(int) % 365
        s_wd = FS + rel_wd
        win = np.take_along_axis(st, s_wd[None] + DAYS, 0)
        acc = np.cumsum(win - pbar[None], 0, dtype="f8")
        wd = s_wd + acc[:274].argmax(0) - FS
        bad_wd = np.isnan(win).any(0) | bad_on | (wd <= on)
        loc["b17on"][i] = np.where(bad_on, -999, on)
        loc["b17wd"][i] = np.where(bad_wd, -999, wd)

        fr = np.take_along_axis(st, FS[None] + DAYS, 0)
        cum = np.cumsum(fr, 0, dtype="f8"); tot = cum[-1]
        badf = np.isnan(fr).any(0) | ~(tot > 0)
        loc["fron"][i] = np.where(badf, -999, (cum >= 0.2 * tot).argmax(0))
        loc["frwd"][i] = np.where(badf, -999, (cum >= 0.8 * tot).argmax(0))
        loc["zwon"][i] = np.where(np.isnan(zon), -999, zon)
        loc["zwwd"][i] = np.where(np.isnan(zwd), -999, zwd)

        e_cal, e_jul = etccdi(st[365:730]), etccdi(st[546:911])
        for k in EXT:
            if k == "cdd":
                v = np.where(SH2D, e_cal[k], e_jul[k])
            else:
                v = np.where(SH2D, e_jul[k], e_cal[k])
            ext[k][i] = v

        cal = st[365:730]
        gmean[i] = float((cal.mean(0) * W2D).sum() / W2D.sum())
        for m in MASKS:
            for r in REGIONS:
                c, w = cells[(m, r)]
                row = dict(year=y, mask=m, region=r)
                if w is None:
                    rows.append(row); continue
                regd[f"{m}_{r}"][i] = cal[:, c] @ w
                for k in EXT:
                    vv = ext[k][i][c].astype("f8"); ok = np.isfinite(vv)
                    row[k] = float((vv[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan
                lc, lw = lcells[(m, r)]
                for k in LOCAL if lc.any() else []:
                    vv = loc[k][i][lc].astype("f8"); vv[vv == -999] = np.nan
                    row[k] = wmedian(vv, lw)
                rows.append(row)
        if i % 20 == 0:
            print(y, len(target), f"gmean={gmean[i]:.3f}", flush=True)
    np.savez_compressed(OUT / f"local_{c0}.npz", years=np.array(ys), **loc, **ext)
    np.savez_compressed(OUT / f"regional_{c0}.npz", years=np.array(ys), gmean=gmean, **regd)
    pd.DataFrame(rows).to_csv(OUT / f"rows_{c0}.csv", index=False)
    print("chunk done", c0, flush=True)
print("ALL DONE")
