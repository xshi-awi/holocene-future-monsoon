import sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import enslib as E

REG = "NAF"
SRCS = E.SRCS
C = dict(np.load(HERE.parent / "cells_NAF.npz"))
LAT, LON, LAND, PRIM, W = C["lat"], C["lon"], C["land"], C["primary"], C["w"]
ROWS = np.unique(LAT)[::-1]

DOM_MAIN = PRIM & LAND & (LAT > 0) & (LAT < 20) & (LON >= -15) & (LON <= 20)
DOM_SENS = PRIM & LAND & (LAT > 0)


def years(src):
    return np.load(HERE.parent / f"years_{src}.npy")


def grid(src):
    return np.load(HERE.parent / f"grid_NAF_{src}.npy", mmap_mode="r")


def sub(src, sel):
    g = grid(src); idx = np.where(sel)[0]
    out = np.empty(g.shape[:2] + (len(idx),), "f4")
    for i0 in range(0, g.shape[0], 500):
        out[i0:i0 + 500] = np.asarray(g[i0:i0 + 500][:, :, idx], "f4")
    return out


def row_means(src, cellsel, func=None):
    g = grid(src)
    M = np.zeros((len(LAT), len(ROWS)))
    for j, la in enumerate(ROWS):
        s = cellsel & (LAT == la)
        if s.any():
            M[s, j] = 1.0 / s.sum()
    out = np.full(g.shape[:2] + (len(ROWS),), np.nan)
    use = M.sum(1) > 0
    for i0 in range(0, g.shape[0], 500):
        x = np.asarray(g[i0:i0 + 500][:, :, use], "f8")
        if func is not None:
            x = func(x)
        out[i0:i0 + 500] = x @ M[use]
    out[..., M.sum(0) == 0] = np.nan
    return out


def at_lat(rows, lat):
    la = ROWS[::-1]; r = rows[..., ::-1]
    j = int(np.clip(np.searchsorted(la, lat) - 1, 0, len(la) - 2))
    w = (lat - la[j]) / (la[j + 1] - la[j])
    return (1 - w) * r[..., j] + w * r[..., j + 1]


def box_mean(rows, lat0, lat1):
    s = (ROWS >= lat0) & (ROWS < lat1)
    s &= np.isfinite(rows.reshape(-1, rows.shape[-1])).any(0)
    wt = np.cos(np.deg2rad(ROWS[s])); wt = wt / wt.sum()
    return rows[..., s] @ wt


def continuous(a):
    a = np.array(a, "f8"); bad = ~np.isfinite(a).any(axis=tuple(range(1, a.ndim)))
    if bad.any():
        a[bad] = np.nanmean(a[~bad], 0)
    return a.reshape((-1,) + a.shape[2:]), bad


def lowpass(a, period=15.0, order=4):
    x, bad = continuous(a)
    b, aa = butter(order, 2.0 / period)
    y = filtfilt(b, aa, x, axis=0).reshape(a.shape)
    y[bad] = np.nan
    return y


def runmean_cont(a, n):
    x, bad = continuous(a)
    k = np.ones(n) / n
    y = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, x).reshape(a.shape)
    y[bad] = np.nan
    return y


def first_run(mask, start, end, L):
    m = np.asarray(mask, bool)
    for d in range(int(start), int(end) + 1):
        if d + L <= len(m) and m[d:d + L].all():
            return d
    return np.nan


def first_run_vec(mask, start, end, L):
    m = np.asarray(mask, bool); n, T = m.shape
    c = np.concatenate([np.zeros((n, 1), int), np.cumsum(m, 1)], 1)
    d = np.arange(T - L + 1)
    ok = (c[:, d + L] - c[:, d]) == L
    ok[:, :int(start)] = False; ok[:, int(end) + 1:] = False
    has = ok.any(1)
    return np.where(has, ok.argmax(1), np.nan)


def wmedian(vals, w):
    ok = np.isfinite(vals)
    if ok.sum() == 0:
        return np.nan
    v, ww = vals[ok], w[ok]
    o = np.argsort(v); cw = np.cumsum(ww[o]); cw /= cw[-1]
    return float(v[o][np.searchsorted(cw, 0.5)])


def wmedian_rows(D, w, min_frac=0.5):
    out = np.full(D.shape[0], np.nan)
    wt = w / w.sum()
    for i in range(D.shape[0]):
        ok = np.isfinite(D[i])
        if wt[ok].sum() >= min_frac:
            out[i] = wmedian(D[i], w)
    return out
