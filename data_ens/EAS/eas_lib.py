import sys
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent; ENS = HERE.parent; ROOT = ENS.parent
sys.path.insert(0, str(ENS))
import enslib as E
from sigtest import neff

REG = "EAS"
C = dict(np.load(ENS / "cells_EAS.npz"))
LAT, LON, W = C["lat"], C["lon"], C["w"]
NLAT, NLON = 19, 24
assert len(LAT) == NLAT * NLON and np.all(np.diff(LAT.reshape(NLAT, NLON)[:, 0]) < 0)
SECT = (LAT >= 20) & (LAT <= 45) & (LON >= 105) & (LON <= 140)
DOM = {
    "regdef": C["regdef"],
    "kong": C["land"] & (LAT >= 20) & (LAT <= 45) & (LON >= 110) & (LON <= 140),
    "r3": SECT & C["primary"] & C["b17ok"],
    "japan": (LAT >= 25) & (LAT <= 35) & (LON >= 120) & (LON <= 140),
}
assert (DOM["regdef"] == (SECT & C["land"] & C["primary"])).all()
MJJAS = slice(120, 273)


def wmedian(vals, w):
    ok = np.isfinite(vals)
    if ok.sum() == 0:
        return np.nan
    v, ww = vals[ok], w[ok]
    o = np.argsort(v); c = np.cumsum(ww[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def wmed_rows(x, w):
    x2 = x.reshape(-1, x.shape[-1])
    return np.array([wmedian(r, w) for r in x2]).reshape(x.shape[:-1])


def read_cells(src, idx=None, chunk=500, kind="day", ysel=None):
    years, g, _ = E.load(REG, src)
    idx = np.arange(g.shape[2]) if idx is None else np.where(idx)[0] if idx.dtype == bool else idx
    rows = np.arange(g.shape[0]) if ysel is None else np.where(ysel)[0]
    nd = 365 if kind == "day" else 73
    out = np.empty((len(rows), nd, len(idx)), "f4")
    for i0 in range(0, len(rows), chunk):
        r = rows[i0:i0 + chunk]
        a = np.asarray(g[r[0]:r[-1] + 1] if ysel is None else g[r], "f4")[:, :, idx]
        out[i0:i0 + chunk] = a if kind == "day" else a.reshape(a.shape[0], 73, 5, -1).mean(2)
    return years[rows], out


def moving_cells(arr, years, src, cchunk=40):
    out = np.empty(arr.shape, "f4")
    for c0 in range(0, arr.shape[2], cchunk):
        out[:, :, c0:c0 + cchunk] = E.moving(arr[:, :, c0:c0 + cchunk], years, src)
    return out


def _harm12(x, axis=-2):
    f = np.fft.rfft(x, axis=axis); sl = [slice(None)] * x.ndim; sl[axis] = slice(13, None); f[tuple(sl)] = 0
    return np.fft.irfft(f, x.shape[axis], axis=axis)


def wl02(Pc, sel, thr=5.0):
    r = _harm12(np.asarray(Pc, "f8")[..., sel])
    rr = r - r[..., 0:6, :].mean(-2, keepdims=True)
    wet = rr >= thr; has = wet.any(-2)
    on = np.where(has, wet.argmax(-2) * 5 + 2, np.nan)
    peak = r.argmax(-2); p = np.arange(73).reshape((1,) * (r.ndim - 2) + (73, 1))
    after = (p > np.expand_dims(peak, -2)) & ~wet
    wd = np.where(has & after.any(-2), after.argmax(-2) * 5 + 2, np.nan)
    w = W[sel]
    return wmed_rows(on, w), wmed_rows(wd, w)


def smth9(x, p=0.50, q=0.25):
    g = np.array(x, "f8").reshape(x.shape[:-1] + (NLAT, NLON)); out = g.copy()
    c = g[..., 1:-1, 1:-1]
    adj = g[..., :-2, 1:-1] + g[..., 2:, 1:-1] + g[..., 1:-1, :-2] + g[..., 1:-1, 2:]
    dia = g[..., :-2, :-2] + g[..., :-2, 2:] + g[..., 2:, :-2] + g[..., 2:, 2:]
    out[..., 1:-1, 1:-1] = c + p / 4 * (adj - 4 * c) + q / 4 * (dia - 4 * c)
    return out.reshape(x.shape)


def ku06(Pc, sel, thr=0.618, smooth=True, area=False):
    x = smth9(Pc) if smooth else np.asarray(Pc, "f8")
    x = x[..., sel]
    if area:
        w = W[sel] / W[sel].sum(); x = (x @ w)[..., None]
    P = _harm12(x)
    pmax, pmin, ipk = P.max(-2), P.min(-2), P.argmax(-2)
    npi = (P - np.expand_dims(pmin, -2)) / np.expand_dims(pmax - pmin, -2)
    ex = npi > thr
    on_i = ex.argmax(-2); p = np.arange(73).reshape((1,) * (P.ndim - 2) + (73, 1))
    after = (p > np.expand_dims(on_i, -2)) & ~ex
    ok = (ipk >= 12) & (ipk <= 54) & ex.any(-2)
    on = np.where(ok, on_i * 5 + 2, np.nan)
    wd = np.where(ok & after.any(-2), after.argmax(-2) * 5 + 2, np.nan)
    if area:
        return on[..., 0], wd[..., 0]
    w = W[sel]
    return wmed_rows(on, w), wmed_rows(wd, w)


KDAY0, KDAY1 = 90, 273


def kong_prep(Dc):
    x = np.asarray(Dc, "f8")
    xp = np.concatenate([x[..., -3:, :], x, x[..., :3, :]], -2)
    cs = np.cumsum(xp, -2); cs = np.concatenate([np.zeros_like(cs[..., :1, :]), cs], -2)
    rm = (cs[..., 7:, :] - cs[..., :-7, :]) / 7.0
    return rm[..., KDAY0:KDAY1, :] * np.sqrt(W[DOM["kong"]])


def train_som(X, K=5, niter=60, s0=3.0, extra=20):
    mu = X.mean(0); _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    sd = S[0] / np.sqrt(len(X)); M = mu + np.linspace(-1.5, 1.5, K)[:, None] * sd * Vt[0]
    pos = np.arange(K)
    sig = np.concatenate([s0 * (1.0 / s0) ** (np.arange(niter) / (niter - 1)), np.ones(extra)])
    for s in sig:
        bmu = ((X[:, None, :] - M[None]) ** 2).sum(-1).argmin(1)
        h = np.maximum(0, 1 - ((pos[:, None] - pos[None, :]) / s) ** 2)
        H = h[:, bmu]; den = H.sum(1, keepdims=True)
        M = np.where(den > 0, (H @ X) / np.where(den > 0, den, 1), M)
    return M


def som_assign(Xd, M):
    d = ((Xd[..., None, :] - M) ** 2).sum(-1)
    return d.argmin(-1)


def _first_run(mask, start=0, L=10):
    n = len(mask); i = start
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= L or j == n:
                return i
            i = j
        else:
            i += 1
    return None


def kong_dates(lab, stage_on=3, stage_end=5, L=10):
    l2 = lab.reshape(-1, lab.shape[-1]); on = np.full(len(l2), np.nan); wd = np.full(len(l2), np.nan)
    for i, r in enumerate(l2):
        k = _first_run(r >= stage_on, 0, L)
        if k is not None:
            on[i] = k + KDAY0
            e = _first_run(r == stage_end, k + 1, L)
            if e is not None:
                wd[i] = e + KDAY0
    return on.reshape(lab.shape[:-1]), wd.reshape(lab.shape[:-1])


def clim_windows(src):
    typ = "holo" if src == "holo" else "fut"
    w = tuple(k for k, v in E.WIN.items() if v[0] == typ)
    return w + (("h33late", "h33early") if src == "holo" else ())


def window_years(wname, src_years):
    if wname == "h33late":
        return np.isin(src_years, E.H33_LATE)
    if wname == "h33early":
        return np.isin(src_years, E.H33_EARLY)
    _, a, b = E.WIN[wname]
    return (src_years >= a) & (src_years <= b)


def clim_window(X, years, src, fn, infl_series, rng, nb=1000):
    ok = np.isfinite(X.reshape(len(X), -1)).all(1); X = X[ok]; yrs = years[ok]; infl_series = infl_series[ok]
    n = len(X); flat = X.reshape(n, -1).astype("f8")
    on, wd = fn(flat.mean(0).reshape((1,) + X.shape[1:]))
    cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=nb)
    reps = (cnt @ flat / n).reshape((nb,) + X.shape[1:])
    ron, rwd = [], []
    for b0 in range(0, nb, 100):
        a, b = fn(reps[b0:b0 + 100]); ron.append(a); rwd.append(b)
    ron, rwd = np.concatenate(ron), np.concatenate(rwd)
    infl = n / neff(infl_series)
    vbar = np.mean(E.ve(yrs, src))
    out = {"n": n, "n_eff": n / infl}
    for v, d, rep in (("on", on[0], ron), ("wd", wd[0], rwd), ("len", wd[0] - on[0], rwd - ron)):
        out[v] = dict(date=d, dVE=(d - vbar) if v != "len" else d, var=np.nanvar(rep, ddof=1) * infl)
    return out


def clim_test(A, B):
    res = {}
    for v, col in (("on", "on_dVE"), ("wd", "wd_dVE"), ("len", "len")):
        qa, qb = A[v]["var"], B[v]["var"]; d = B[v]["dVE"] - A[v]["dVE"]; se = np.sqrt(qa + qb)
        if not np.isfinite(d):
            p = np.nan
        elif se > 0:
            dof = (qa + qb) ** 2 / (qa ** 2 / (A["n_eff"] - 1) + qb ** 2 / (B["n_eff"] - 1))
            p = float(2 * stats.t.sf(abs(d) / se, dof))
        else:
            p = 1.0 if d == 0 else 0.0
        res[col] = dict(delta=d, se=se, p=p, neff_ref=A["n_eff"], neff_new=B["n_eff"],
                        mean_ref=A[v]["dVE"], mean_new=B[v]["dVE"])
    return res


PERIOD_WINS = {
    **{k: v for k, v in E.PERIODS.items()},
    "holo33": ("h33late", "holo", "h33early", "holo"),
}
