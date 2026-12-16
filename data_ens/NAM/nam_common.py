import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import enslib as E

REG = "NAM"
C = dict(np.load(HERE.parent / "cells_NAM.npz"))
LAT, LON, LAND, W = C["lat"], C["lon"], C["land"], C["w"]


def box(la0, la1, lo0, lo1, land=True):
    m = (LAT >= la0) & (LAT <= la1) & (LON >= lo0) & (LON <= lo1)
    return m & LAND if land else m


HIG99_PTS = {
    "nwmex": [(30, -112.5), (30, -110), (30, -107.5), (28, -110), (28, -107.5), (28, -105), (26, -107.5), (26, -105)],
    "swmex": [(24, -107.5), (24, -105), (22, -105), (22, -102.5), (20, -105), (20, -102.5), (18, -102.5), (18, -100),
              (16, -97.5)],
}


def hig99_cells(pts):
    m = np.zeros(LAT.size, bool)
    for la, lo in pts:
        b = (np.abs(LAT - la) <= 1) & (np.abs(LON - lo) <= 1.25)
        m |= (b & LAND) if (b & LAND).any() else b
    return m


DOM = {
    "core": C["regdef"].astype(bool),
    "sa14": box(20, 37, -112, -103, land=False),
    "gf21": box(20, 27, -110, -103, land=False),
    "nwmex": hig99_cells(HIG99_PTS["nwmex"]),
    "swmex": hig99_cells(HIG99_PTS["swmex"]),
    "aznm": box(31.5, 36.5, -113, -106.5),
}
OBS_BOX = {"nwmex": HIG99_PTS["nwmex"], "swmex": HIG99_PTS["swmex"], "gf21": (20, 27, -110, -103)}

VE_REF = 78.0


def ve_anchor(cal_day, ve_y):
    return int(np.round(cal_day - VE_REF + ve_y))


def pentads(x):
    return x[..., :365].reshape(x.shape[:-1] + (73, 5)).mean(-1)


def first_run(mask, n, start=0, stop=None):
    stop = len(mask) if stop is None else stop
    run = 0
    for i in range(start, min(stop + n - 1, len(mask))):
        run = run + 1 if mask[i] else 0
        if run >= n:
            j = i - n + 1
            return float(j) if j < stop else np.nan
    return np.nan
