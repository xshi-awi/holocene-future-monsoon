import sys
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent; ENS = HERE.parent; ROOT = ENS.parent
sys.path.insert(0, str(ENS))
import enslib
from sigtest import neff

C = dict(np.load(ENS / "cells_WNP.npz"))
LATS = np.unique(C["lat"]); LONS = np.unique(C["lon"])


def cell_index(lat_lo, lat_hi, lon_lo, lon_hi, closed=True):
    la, lo = C["lat"], C["lon"]
    if closed:
        return (la >= lat_lo) & (la <= lat_hi) & (lo >= lon_lo) & (lo <= lon_hi)
    return (la >= lat_lo) & (la < lat_hi) & (lo >= lon_lo) & (lo < lon_hi)


WW = C["regdef"].astype(bool)
R = cell_index(5, 20, 105, 150, closed=False) & C["primary"].astype(bool)
R3 = R & C["b17ok"].astype(bool)
_ilat = np.searchsorted(LATS, C["lat"]); _ilon = np.searchsorted(LONS, C["lon"])
_wl = np.unique(_ilat[WW]); _wo = np.unique(_ilon[WW])
WWH = np.isin(_ilat, np.arange(_wl.min() - 1, _wl.max() + 2)) & np.isin(_ilon, np.arange(_wo.min() - 1, _wo.max() + 2))


def halo_layout(sel=WWH, inner=WW):
    idx = np.where(sel)[0]
    o = np.lexsort((_ilon[idx], _ilat[idx])); idx = idx[o]
    nla = len(np.unique(_ilat[idx])); nlo = len(np.unique(_ilon[idx]))
    assert nla * nlo == len(idx)
    pos_inner = np.where(inner[idx])[0]
    return idx, (nla, nlo), pos_inner


def wmedian(vals, w):
    ok = np.isfinite(vals)
    if ok.sum() == 0:
        return np.nan
    v, ww = vals[ok], w[ok]
    o = np.argsort(v); c = np.cumsum(ww[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def wmedian_rows(A, w):
    return np.array([wmedian(a, w) for a in A])


def pentads(a):
    s = a.shape
    return np.asarray(a, "f8").reshape(s[:-2] + (73, 5, s[-1])).mean(-2)


def harm(Pc, n=12):
    f = np.fft.rfft(Pc, axis=-2); f[..., n + 1:, :] = 0
    return np.fft.irfft(f, 73, axis=-2)


def wl02_cells(Pc):
    r = harm(Pc)
    rr = r - r[..., 0:6, :].mean(-2, keepdims=True)
    wet = rr >= 5.0; has = wet.any(-2)
    on = np.where(has, wet.argmax(-2) * 5 + 2, np.nan)
    peak = r.argmax(-2)
    p = np.arange(73).reshape((1,) * (r.ndim - 2) + (73, 1))
    after = (p > np.expand_dims(peak, -2)) & ~wet
    wd = np.where(has & after.any(-2), after.argmax(-2) * 5 + 2, np.nan)
    return on, wd


def smooth9(F, shape):
    s = F.shape[:-1]; G = F.reshape(s + shape)
    P = np.pad(G, [(0, 0)] * len(s) + [(1, 1), (1, 1)], constant_values=np.nan)
    acc = np.zeros_like(G); cnt = np.zeros_like(G)
    for di in (0, 1, 2):
        for dj in (0, 1, 2):
            x = P[..., di:di + shape[0], dj:dj + shape[1]]
            ok = np.isfinite(x); acc += np.where(ok, x, 0); cnt += ok
    return (acc / cnt).reshape(s + (shape[0] * shape[1],))


KU_LAYOUT = halo_layout()
P_MAR1, P_SEP30 = 59, 272


def ku06_cells(Pc_halo):
    idx, shape, inner = KU_LAYOUT
    r = smooth9(harm(Pc_halo), shape)[..., inner]
    pmax, pmin = r.max(-2, keepdims=True), r.min(-2, keepdims=True)
    npi = (r - pmin) / (pmax - pmin)
    cen = np.arange(73) * 5 + 2
    pk = cen[r.argmax(-2)]; okc = (pk >= P_MAR1) & (pk <= P_SEP30)
    hi = npi > 0.618
    has = hi.any(-2)
    on_k = hi.argmax(-2)
    p = np.arange(73).reshape((1,) * (r.ndim - 2) + (73, 1))
    low_after = (p > np.expand_dims(on_k, -2)) & (npi < 0.618)
    wd_k = low_after.argmax(-2)
    on = np.where(has & okc, on_k * 5 + 2, np.nan)
    wd = np.where(has & okc & low_after.any(-2), wd_k * 5 + 2, np.nan)
    return on, wd


def mm94_cells(Oc, longest=True):
    o = 0.25 * np.roll(Oc, 1, -2) + 0.5 * Oc + 0.25 * np.roll(Oc, -1, -2)
    y0 = o.mean(-2, keepdims=True)
    low = o < y0
    if not longest:
        has = low.any(-2); on_k = low.argmax(-2)
        p = np.arange(73).reshape((1,) * (o.ndim - 2) + (73, 1))
        rec = (p > np.expand_dims(on_k, -2)) & ~low
        wd_k = rec.argmax(-2) - 1
        return np.where(has, on_k * 5 + 2, np.nan), np.where(has & rec.any(-2), wd_k * 5 + 2, np.nan)
    L = np.moveaxis(low, -2, -1)
    flat = L.reshape(-1, 73); on = np.full(len(flat), np.nan); wd = np.full(len(flat), np.nan)
    for i, row in enumerate(flat):
        best, s0, start = 0, None, None
        for k in range(74):
            if k < 73 and row[k]:
                if start is None:
                    start = k
            elif start is not None:
                if k - start > best:
                    best, s0 = k - start, start
                start = None
        if s0 is not None:
            on[i], wd[i] = s0 * 5 + 2, (s0 + best - 1) * 5 + 2
    sh = L.shape[:-1]
    return on.reshape(sh), wd.reshape(sh)


def median_dates(fn, X, w):
    on, wd = fn(X)
    if on.ndim == 1:
        return wmedian(on, w), wmedian(wd, w)
    return wmedian_rows(on.reshape(-1, on.shape[-1]), w).reshape(on.shape[:-1]), \
        wmedian_rows(wd.reshape(-1, wd.shape[-1]), w).reshape(wd.shape[:-1])


def clim_yearly(fn, Pp, years, src, w, chunk=400):
    Pm = enslib.moving(Pp, years, src)
    on = np.full(len(years), np.nan); wd = np.full(len(years), np.nan)
    for i0 in range(0, len(years), chunk):
        on[i0:i0 + chunk], wd[i0:i0 + chunk] = median_dates(fn, Pm[i0:i0 + chunk], w)
    return on, wd


def clim_window(fn, Pp, years, sel_years, w, wn, src, rng, nb=1000):
    sel = np.where(np.isin(years, sel_years))[0]
    P = Pp[sel]; ok = np.isfinite(P).all((1, 2)); P = P[ok]; yrs = np.asarray(years)[sel][ok]
    n = len(P); flat = P.reshape(n, -1)
    on, wd = median_dates(fn, P.mean(0), w)
    cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=nb)
    reps = (cnt @ flat / n).reshape((nb,) + P.shape[1:])
    ron, rwd = median_dates(fn, reps, w)
    ww = wn / wn.sum()
    infl = n / neff((P[:, 24:55, :] @ ww).mean(1))
    ve = float(np.mean(enslib.ve(yrs, src)))
    out = dict(n=n, n_eff=n / infl)
    for v, d, rp in (("on", on - ve, ron), ("wd", wd - ve, rwd), ("len", wd - on, rwd - ron)):
        out[v] = dict(d=d, var=np.nanvar(rp, ddof=1) * infl, nanfrac=float(np.mean(~np.isfinite(rp))))
    return out


def clim_test(A, B):
    res = {}
    for v in ("on", "wd", "len"):
        qa, qb = A[v]["var"], B[v]["var"]; se = np.sqrt(qa + qb); d = B[v]["d"] - A[v]["d"]
        if not np.isfinite(se) or not np.isfinite(d):
            res[v] = (d, np.nan, np.nan); continue
        if se == 0:
            res[v] = (d, 0.0, 1.0 if d == 0 else 0.0); continue
        dof = (qa + qb) ** 2 / (qa ** 2 / (A["n_eff"] - 1) + qb ** 2 / (B["n_eff"] - 1))
        res[v] = (d, se, float(2 * stats.t.sf(abs(d) / se, dof)))
    return res


def window_years(name):
    if name == "h33_early":
        return enslib.H33_EARLY
    if name == "h33_late":
        return enslib.H33_LATE
    _, a, b = enslib.WIN[name]
    yrs = np.arange(a, b + 1)
    return yrs


PERIODS_ALL = dict(enslib.PERIODS)
PERIODS_ALL["holo33"] = ("h33_late", "holo", "h33_early", "holo")


def clim_deltas(defn, fn, data, w, wn, rng, periods=PERIODS_ALL, var_wn=None, cache=None):
    cache = {} if cache is None else cache
    rows = []
    for per, (wa, sa, wb, sb) in periods.items():
        if sa not in data or sb not in data:
            continue
        for key, src in ((wa, sa), (wb, sb)):
            if (key, src) not in cache:
                Pp, yrs = data[src]
                cache[(key, src)] = clim_window(fn, Pp, yrs, window_years(key), w, wn, src, rng)
        A, B = cache[(wa, sa)], cache[(wb, sb)]
        t = clim_test(A, B)
        for v, col in (("on", "on_dVE"), ("wd", "wd_dVE"), ("len", "len")):
            d, se, p = t[v]
            rows.append(dict(defn=defn, kind="clim", period=per, var=col, delta=d, se=se, p=p,
                             neff_ref=A["n_eff"], neff_new=B["n_eff"], mean_ref=A[v]["d"], mean_new=B[v]["d"]))
    return rows


def cumanom(F, pbar, last_ok=274):
    Cc = np.cumsum(F - pbar[:, None], 1)
    on = np.argmin(Cc[:, :last_ok], 1) + 1
    wd = np.array([o + np.argmax(c[o:]) for o, c in zip(on, Cc)])
    bad = ~np.isfinite(F).all(1) | ~np.isfinite(pbar)
    return np.where(bad, np.nan, on).astype(float), np.where(bad, np.nan, wd).astype(float)


def fracacc(F, lo=0.2, hi=0.8):
    cum = np.cumsum(F, 1); tot = cum[:, -1:]
    on = (cum >= lo * tot).argmax(1).astype(float); wd = (cum >= hi * tot).argmax(1).astype(float)
    bad = ~np.isfinite(F).all(1) | ~(tot[:, 0] > 0)
    return np.where(bad, np.nan, on), np.where(bad, np.nan, wd)


def daily_clim_stats(D, years, src, chunk=12):
    ny, _, nc = D.shape
    out = {k: np.full((ny, nc), np.nan) for k in ("pbar", "ds", "de", "dmax", "a2a1")}
    for c0 in range(0, nc, chunk):
        cl = enslib.moving(D[:, :, c0:c0 + chunk], years, src)
        pb = cl.mean(1)
        Cc = np.cumsum(cl - pb[:, None, :], 1)
        ok = np.isfinite(cl).all(1)
        f = np.fft.rfft(np.where(np.isfinite(cl), cl, 0), axis=1)
        a1 = 2 * np.abs(f[:, 1]) / 365.0; a2 = 2 * np.abs(f[:, 2]) / 365.0
        dmax = (-np.angle(f[:, 1]) * 365.0 / (2 * np.pi)) % 365.0
        out["pbar"][:, c0:c0 + chunk] = np.where(ok, pb, np.nan)
        out["ds"][:, c0:c0 + chunk] = np.where(ok, np.argmin(np.where(np.isfinite(Cc), Cc, np.inf), 1), np.nan)
        out["de"][:, c0:c0 + chunk] = np.where(ok, np.argmax(np.where(np.isfinite(Cc), Cc, -np.inf), 1), np.nan)
        out["dmax"][:, c0:c0 + chunk] = np.where(ok, dmax, np.nan)
        out["a2a1"][:, c0:c0 + chunk] = np.where(ok, a2 / a1, np.nan)
    return out


def dunning(D, S, skip):
    ny, _, nc = D.shape
    on = np.full((ny, nc), np.nan); wd = np.full((ny, nc), np.nan)
    for i in range(1, ny - 1):
        st = D[i - 1:i + 2]
        if not np.isfinite(st).all():
            continue
        st = st.reshape(3 * 365, nc)
        for c in range(nc):
            if skip[c] or not np.isfinite(S["ds"][i, c]):
                continue
            ds, de, pb = int(S["ds"][i, c]), int(S["de"][i, c]), S["pbar"][i, c]
            if de <= ds:
                de += 365
            s = 365 + ds - 50; e = min(365 + de + 50, 1095)
            A = np.cumsum(st[s:e, c] - pb); k1 = int(A.argmin()); k2 = k1 + int(A[k1:].argmax())
            on[i, c] = s + k1 + 1 - 365; wd[i, c] = s + k2 - 365
    return on, wd


def b17core(D, S):
    ny, _, nc = D.shape
    on = np.full((ny, nc), np.nan); wd = np.full((ny, nc), np.nan)
    days = np.arange(365)[:, None]
    for i in range(1, ny - 2):
        st = D[i - 1:i + 3].reshape(4 * 365, nc)
        dm = S["dmax"][i]; pb = S["pbar"][i]
        if not np.isfinite(dm).all():
            continue
        rel_on = np.rint((dm + 182.5) % 365).astype(int) % 365
        rel_on = np.where(rel_on > 275, rel_on - 365, rel_on)
        s_on = 365 + rel_on
        win = np.take_along_axis(st, s_on[None] + days, 0)
        acc = np.cumsum(win - pb[None], 0)
        o = s_on + acc[:274].argmin(0) + 1 - 365
        bad_on = np.isnan(win).any(0)
        rel_wd = np.rint(dm % 365).astype(int) % 365
        s_wd = 365 + rel_wd
        win = np.take_along_axis(st, s_wd[None] + days, 0)
        acc = np.cumsum(win - pb[None], 0)
        x = s_wd + acc[:274].argmax(0) - 365
        bad_wd = np.isnan(win).any(0) | bad_on | (x <= o)
        on[i] = np.where(bad_on, np.nan, o); wd[i] = np.where(bad_wd, np.nan, x)
    return on, wd
