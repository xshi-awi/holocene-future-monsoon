#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_ens")); sys.path.insert(0, str(ROOT / "data_unified"))
import enslib as E
import unified as U

EV82 = (1608, 1682); REF = (9701, 9800); L = 30
M = np.load(ROOT / "data_unified/ref/masks.npz")
PRIM, B17OK = M["primary"], M["primary"] & M["b17ok"]
VARS = {"rx1day": "pct", "sdii": "pct", "r95ptot": "abs", "b17on": "date", "b17wd": "date"}


def load(src, var):
    if src == "holo":
        files = sorted((ROOT / "data_unified/out_holo").glob("local_*.npz"))
    else:
        files = [ROOT / f"data_unified/out_fut_{src}/local_1951.npz"]
    Y, X = [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        Y.append(z["years"]); X.append(z[var])
    y = np.concatenate(Y); x = np.concatenate(X).astype("f4")
    if VARS[var] == "date":
        x[x <= -900] = np.nan
        ve = E.ve(y, "holo" if src == "holo" else f"fut_{src}")
        x = x + U.FRAME_OFF[None].astype("f4") - ve[:, None, None].astype("f4")
    return y, x


def winmean(y, x, a, b):
    s = (y >= a) & (y <= b); v = x[s]
    n = np.isfinite(v).sum(0)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(v, 0)
    m[n < 20] = np.nan
    return m


out = dict(lat=U.LAT, lon=U.LON, primary=PRIM, b17ok=B17OK)
for var, kind in VARS.items():
    y, x = load("holo", var)
    ref = winmean(y, x, *REF)
    wins = [(a, a + L - 1) for a in range(1500, 9801 - L + 1, L) if a + L - 1 < EV82[0] or a > EV82[1]]
    W = np.stack([winmean(y, x, a, b) for a, b in wins])
    W = 100 * (W - ref) / ref if kind == "pct" else W - ref
    with np.errstate(invalid="ignore"):
        hmin, hmax = np.nanmin(W, 0), np.nanmax(W, 0)
    msk = B17OK if kind == "date" else PRIM
    for scn in ("ssp585", "ssp245"):
        yf, xf = load(scn, var)
        f = winmean(yf, xf, 2070, 2099)
        f = 100 * (f - ref) / ref if kind == "pct" else f - ref
        flag = np.where(f > hmax, 1.0, np.where(f < hmin, -1.0, 0.0))
        flag[~msk | ~np.isfinite(f) | ~np.isfinite(hmin)] = np.nan
        out.update({f"{var}_{scn}_hmin": hmin, f"{var}_{scn}_hmax": hmax, f"{var}_{scn}_fut": f, f"{var}_{scn}_flag": flag})
        w = np.cos(np.deg2rad(U.LAT))[:, None] * np.ones_like(flag)
        ok = np.isfinite(flag)
        print(f"{var:8s} {scn}: cells {ok.sum():5d}  area above {100 * w[flag == 1].sum() / w[ok].sum():5.1f}%  "
              f"below {100 * w[flag == -1].sum() / w[ok].sum():5.1f}%")
np.savez_compressed(HERE / "grid_range.npz", **out)
