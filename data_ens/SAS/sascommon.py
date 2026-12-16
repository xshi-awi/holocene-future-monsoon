import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ENS = HERE.parent; ROOT = ENS.parent
sys.path.insert(0, str(ENS)); sys.path.insert(0, str(ROOT / "data_unified"))
import enslib as E
from sigtest import neff

REG = "SAS"
CELLS = dict(np.load(ENS / "cells_SAS.npz"))
INDIA = CELLS["regdef"].copy()
KERALA = ((CELLS["lat"] > 8) & (CELLS["lat"] < 12.5) & (CELLS["lon"] > 74) & (CELLS["lon"] < 77.5))
W = CELLS["w"]
VE_MOD = 78.5


def wmedian(vals, w):
    v = np.asarray(vals, "f8")
    flat = v.reshape(-1, v.shape[-1]); out = np.full(flat.shape[0], np.nan)
    for i, x in enumerate(flat):
        ok = np.isfinite(x)
        if ok.any():
            o = np.argsort(x[ok]); c = np.cumsum(w[ok][o])
            out[i] = x[ok][o][np.searchsorted(c, 0.5 * c[-1])]
    return out.reshape(v.shape[:-1])


def ve_day(years, src, D0):
    return np.round(E.ve(years, src) + D0 - VE_MOD).astype(int)


def load_cells(src, sel):
    years, g, _ = E.load(REG, src)
    idx = np.where(sel)[0]
    out = np.empty((len(years), 365, len(idx)), "f4")
    for i0 in range(0, len(years), 500):
        out[i0:i0 + 500] = np.asarray(g[i0:i0 + 500][:, :, idx], "f4")
    return years, out


def moving_chunked(a, years, src, step=8):
    out = np.empty(a.shape, "f4")
    for c0 in range(0, a.shape[-1], step):
        out[..., c0:c0 + step] = E.moving(a[..., c0:c0 + step], years, src)
    return out


def neighbours(sel):
    key = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(CELLS["iy"], CELLS["ix"]))}
    nb = []
    for k in np.where(sel)[0]:
        y, x = CELLS["iy"][k], CELLS["ix"][k]
        nb.append([key.get((int(y + dy), int(x + dx)), -1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    return np.array(nb)


def window_years(years, src, wname):
    s, a, b = E.WIN[wname]
    ok = (years >= a) & (years <= b)
    if src != "holo":
        ok &= ~np.isin(years, E.EXCL_FUT)
    return ok


def clim_delta(fun, A, B, yA, yB, srcA, srcB, wtsA, wtsB, rng, nb=1000):
    from scipy import stats
    res, parts = {}, []
    for P, yy, src, wts in ((A, yA, srcA, wtsA), (B, yB, srcB, wtsB)):
        ok = np.isfinite(P.reshape(len(P), -1)).all(1); P = P[ok]; yy = yy[ok]; wts = wts[ok]
        n = len(P)
        on, wd = fun(P.mean(0))
        cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=nb).astype("f4")
        flat = P.reshape(n, -1)
        ron, rwd = np.empty(nb), np.empty(nb)
        for i0 in range(0, nb, 50):
            reps = (cnt[i0:i0 + 50] @ flat / n).reshape((-1,) + P.shape[1:])
            o, w_ = fun(reps); ron[i0:i0 + 50] = o; rwd[i0:i0 + 50] = w_
        infl = n / neff(wts)
        ve = float(np.mean(E.ve(yy, src)))
        parts.append(dict(n_eff=n / infl, on=on - ve, wd=wd - ve, len=wd - on,
                          v_on=np.nanvar(ron, ddof=1) * infl, v_wd=np.nanvar(rwd, ddof=1) * infl,
                          v_len=np.nanvar(rwd - ron, ddof=1) * infl))
    a, b = parts
    for v in ("on", "wd", "len"):
        qa, qb = a["v_" + v], b["v_" + v]; se = np.sqrt(qa + qb); d = b[v] - a[v]
        if se > 0:
            dof = (qa + qb) ** 2 / (qa ** 2 / (a["n_eff"] - 1) + qb ** 2 / (b["n_eff"] - 1))
            p = float(2 * stats.t.sf(abs(d) / se, dof))
        else:
            dof, p = np.nan, (1.0 if d == 0 else 0.0)
        res[v] = (d, se, p, a[v], b[v], a["n_eff"], b["n_eff"], dof)
    return res


VMAP = {"on": "on_dVE", "wd": "wd_dVE", "len": "len"}


def period_pairs():
    out = [(p, wa, sa, wb, sb) for p, (wa, sa, wb, sb) in E.PERIODS.items()]
    out.append(("holo33", "late33", "holo", "early33", "holo"))
    return out


def sel_years(years, src, wname):
    if wname == "late33":
        return np.isin(years, E.H33_LATE)
    if wname == "early33":
        return np.isin(years, E.H33_EARLY)
    return window_years(years, src, wname)
