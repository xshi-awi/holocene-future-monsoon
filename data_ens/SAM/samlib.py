import sys
from pathlib import Path
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import enslib

REG = "SAM"
MON0 = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
PRE = 16
OBS_FRAC = {3.5: 0.512, 4.0: 0.485, 4.5: 0.458}


def domains(c):
    lat, lon = c["lat"], c["lon"]
    sector = c["primary"] & (lat >= -30) & (lat < 0) & (lon >= -90) & (lon < -30)
    sams = c["land"] & (lat >= -30) & (lat <= 5) & (lon >= -75) & (lon <= -35)
    boxes = []
    for la0 in (-20, -15):
        for lo0 in (-60, -55):
            boxes.append(c["regdef"] & (lat >= la0) & (lat < la0 + 5) & (lon >= lo0) & (lon < lo0 + 5))
    return dict(gan=c["regdef"], sector=sector, sector_b17=sector & c["b17ok"], sams=sams, boxes=boxes)


def smooth31(clim):
    ext = np.concatenate([clim[..., -15:], clim, clim[..., :15]], -1)
    k = np.ones(31) / 31
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), -1, ext)


def qm_threshold(clim_sm, frac):
    return np.quantile(clim_sm, 1 - frac, axis=-1)


def two_years(S):
    nxt = np.vstack([S[1:], np.full((1,) + S.shape[1:], np.nan)])
    return np.concatenate([S, nxt], 1)


def pentads_jul(S2):
    o = 181 - 5 * PRE
    n = (730 - o) // 5
    return S2[:, o:o + 5 * n].reshape(S2.shape[0], n, 5).mean(2)


def pent_date(k):
    return 181 + 5 * np.asarray(k, "f8") + 2


@njit(cache=True)
def _cnt(x, a, b, thr, above):
    n = 0
    for j in range(a, b):
        if above:
            if x[j] > thr:
                n += 1
        else:
            if x[j] < thr:
                n += 1
    return n


@njit(cache=True)
def gan_rule(P, U, thr, k0, k1, kend, use_wind, use_pk):
    ny = P.shape[0]; on = np.full(ny, -999); wd = np.full(ny, -999)
    for i in range(ny):
        x = P[i]
        if np.isnan(x[PRE:PRE + 73]).any():
            continue
        for k in range(k0, k1):
            j = k + PRE
            okw = (U[i, j] > 0) if use_wind else True
            okp = (x[j] > thr[i]) if use_pk else True
            if okw and okp and _cnt(x, j + 1, j + 9, thr[i], True) >= 6:
                on[i] = k; break
        if on[i] == -999:
            continue
        for k in range(on[i] + 1, kend):
            j = k + PRE
            okw = (U[i, j] < 0) if use_wind else True
            okp = (x[j] < thr[i]) if use_pk else True
            if okw and okp and _cnt(x, j + 1, j + 9, thr[i], False) >= 6:
                wd[i] = k; break
    return on, wd


@njit(cache=True)
def marengo_rule(P, t0, tlo, thi, k0, k1, kend):
    ny = P.shape[0]; on = np.full(ny, -999); wd = np.full(ny, -999)
    for i in range(ny):
        x = P[i]
        if np.isnan(x).any():
            continue
        for k in range(k0, k1):
            j = k + PRE
            if x[j] > t0[i] and _cnt(x, j - 8, j, tlo[i], False) >= 6 and _cnt(x, j + 1, j + 9, thi[i], True) >= 6:
                on[i] = k; break
        if on[i] == -999:
            continue
        for k in range(on[i] + 1, kend):
            j = k + PRE
            if x[j] < t0[i] and _cnt(x, j - 8, j, thi[i], True) >= 6 and _cnt(x, j + 1, j + 9, tlo[i], False) >= 6:
                wd[i] = k; break
    return on, wd


@njit(cache=True)
def nfr_rule(P, T, k0, k1):
    ny = P.shape[0]; on = np.full(ny, -999)
    for i in range(ny):
        x = P[i]
        if np.isnan(x).any():
            continue
        for k in range(k0, k1):
            j = k + PRE
            pre = 0; post = 0; peak = 0
            for q in range(j - 8, j):
                if x[q] <= T[i] - 0.5:
                    pre += 1
            for q in range(j + 1, j + 9):
                if x[q] >= T[i] + 0.5:
                    post += 1
                if x[q] >= 2 * T[i]:
                    peak += 1
            if pre >= 6 and (post >= 6 or peak >= 3):
                on[i] = k; break
    return on


@njit(cache=True)
def kousky_rule(O, thr, k0, k1, kend):
    ny = O.shape[0]; on = np.full(ny, -999); wd = np.full(ny, -999)
    for i in range(ny):
        x = O[i]
        if np.isnan(x).any():
            continue
        for k in range(k0, k1):
            j = k + PRE
            if x[j] < thr and _cnt(x, j - 12, j, thr, True) + _eq(x, j - 12, j, thr) >= 10 \
                    and _cnt(x, j + 1, j + 13, thr, False) >= 10:
                on[i] = k; break
        if on[i] == -999:
            continue
        for k in range(on[i] + 1, kend):
            j = k + PRE
            if x[j] >= thr and _cnt(x, j - 12, j, thr, False) >= 10 \
                    and _cnt(x, j + 1, j + 13, thr, True) + _eq(x, j + 1, j + 13, thr) >= 10:
                wd[i] = k; break
    return on, wd


@njit(cache=True)
def _eq(x, a, b, thr):
    n = 0
    for j in range(a, b):
        if x[j] == thr:
            n += 1
    return n


@njit(cache=True)
def _val(G, yi, d, c):
    yy = yi + d // 365
    if yy < 0 or yy >= G.shape[0]:
        return np.nan
    return G[yy, d % 365, c]


@njit(cache=True)
def lm07_kernel(G, cols, s0, pbar):
    ny = G.shape[0]; nc = cols.shape[0]
    on = np.full((ny, nc), np.nan); wd = np.full((ny, nc), np.nan)
    A = np.empty(366); nxt = np.empty(366, np.int64); st = np.empty(366, np.int64)
    for i in range(ny):
        for c in range(nc):
            if np.isnan(pbar[i, c]):
                continue
            s = s0[i, c]; bad = False
            A[0] = 0.0
            for t in range(365):
                v = _val(G, i, s + t, cols[c])
                if np.isnan(v):
                    bad = True; break
                A[t + 1] = A[t] + v - pbar[i, c]
            if bad:
                continue
            sp = 0
            for j in range(365, -1, -1):
                while sp > 0 and A[st[sp - 1]] > A[j]:
                    sp -= 1
                nxt[j] = st[sp - 1] if sp > 0 else 366
                st[sp] = j; sp += 1
            best = -1; rb = -1
            for r in range(365):
                L = nxt[r] - r - 1
                if L > best:
                    best = L; rb = r
            if best <= 0:
                continue
            e = nxt[rb]; am = rb + 1
            for j in range(rb + 1, e):
                if A[j] > A[am]:
                    am = j
            on[i, c] = s + rb
            wd[i, c] = s + am - 1
    return on, wd


@njit(cache=True)
def b17_kernel(G, cols, t0, pc, sign, nsearch):
    ny = G.shape[0]; nc = cols.shape[0]
    out = np.full((ny, nc), np.nan)
    for i in range(ny):
        for c in range(nc):
            if np.isnan(pc[i, c]):
                continue
            s = t0[i, c]
            dprev = np.nan
            D = np.empty(nsearch + 4)
            bad = False
            for t in range(nsearch + 4):
                cc = cols[c]
                a = _val(G, i, s + t - 2, cc); b = _val(G, i, s + t - 1, cc); d = _val(G, i, s + t, cc)
                if np.isnan(a) or np.isnan(b) or np.isnan(d):
                    bad = True; break
                D[t] = (a + b + d) / 3.0 - pc[i, c]
            if bad:
                continue
            for t in range(1, nsearch + 1):
                if sign * D[t - 1] <= 0 and sign * D[t] > 0 and sign * D[t + 1] > 0 and sign * D[t + 2] > 0:
                    out[i, c] = s + t - 1
                    break
    return out


@njit(cache=True)
def wmedian_rows(D, w):
    ny, nc = D.shape
    out = np.full(ny, np.nan)
    for i in range(ny):
        v = D[i]; ok = ~np.isnan(v)
        if ok.sum() == 0:
            continue
        vv = v[ok]; ww = w[ok]
        o = np.argsort(vv)
        cs = np.cumsum(ww[o])
        k = np.searchsorted(cs, 0.5 * cs[-1])
        out[i] = vv[o][k]
    return out


def moving_quantile_mask(D, years, src, k=3.0):
    import pandas as pd
    W = 101 if src == "holo" else 31
    out = D.copy()
    for c in range(D.shape[1]):
        s = pd.Series(D[:, c], index=years)
        if src != "holo":
            s[np.isin(years, enslib.EXCL_FUT) | (years < 1951)] = np.nan
        r = s.rolling(W, center=True, min_periods=W // 3)
        med, q1, q3 = r.median(), r.quantile(0.25), r.quantile(0.75)
        bad = (np.abs(s - med) > k * (q3 - q1)).values
        out[bad, c] = np.nan
    return out


def cell_stats(G, cols):
    ny = G.shape[0]; nc = len(cols)
    am = np.empty((ny, nc)); mm = np.empty((ny, 12, nc))
    e = np.exp(-2j * np.pi * np.arange(365) / 365); c1 = np.empty((ny, nc), complex)
    bounds = list(MON0) + [365]
    for i0 in range(0, ny, 500):
        x = np.asarray(G[i0:i0 + 500][:, :, cols], "f8")
        am[i0:i0 + 500] = x.mean(1)
        for m in range(12):
            mm[i0:i0 + 500, m] = x[:, bounds[m]:bounds[m + 1]].mean(1)
        c1[i0:i0 + 500] = np.einsum("ytc,t->yc", x, e)
    return am, mm, c1


def load_cells(g, cols):
    out = np.empty((g.shape[0], 365, len(cols)), "f4")
    for i0 in range(0, g.shape[0], 500):
        out[i0:i0 + 500] = g[i0:i0 + 500][:, :, cols]
    return out


def area_mean_cols(G, pos, w):
    ww = np.asarray(w, "f8") / np.sum(w)
    out = np.empty(G.shape[:2])
    for i0 in range(0, G.shape[0], 500):
        out[i0:i0 + 500] = np.asarray(G[i0:i0 + 500][:, :, pos], "f8") @ ww
    return out
