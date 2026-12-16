#!/usr/bin/env python3
import sys, time
import numpy as np, pandas as pd
from saf_common import HERE, REG, JUL1, cells, load_dom, wmedian, wmedian_rows, frames, moving
import enslib

CH = 24


def moving_rd(arr, years, src):
    W, excl = (50, set()) if src == "holo" else (15, {1951, 1952, 2100})
    a = np.array(arr, "f8"); ok = np.isfinite(a) & ~np.isin(years, list(excl)).reshape((-1,) + (1,) * (a.ndim - 1))
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(np.where(ok, a, 0), 0)])
    cn = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(ok, 0)])
    lo = np.searchsorted(years, years - W); hi = np.searchsorted(years, years + W, side="right")
    with np.errstate(invalid="ignore"):
        return (cs[hi] - cs[lo]) / (cn[hi] - cn[lo])


def dunning(D, years, src, w, a2a1):
    ny, _, nc = D.shape
    ok_cell = ~(a2a1 > 1.0)
    clim = np.empty((ny, 365, nc), "f4")
    for c0 in range(0, nc, 20):
        clim[:, :, c0:c0 + 20] = moving_rd(D[:, :, c0:c0 + 20], years, src)
    on_r, wd_r = np.full(ny, np.nan), np.full(ny, np.nan)
    for i in range(1, ny - 1):
        if not np.isfinite(D[i - 1:i + 2]).all():
            continue
        st = np.concatenate([D[i - 1], D[i], D[i + 1]], 0)
        cl = clim[i]; pb = cl.mean(0)
        Cc = np.cumsum(cl - pb, 0); ds = Cc.argmin(0); de = Cc.argmax(0); de = np.where(de <= ds, de + 365, de)
        ons, wds = np.full(nc, np.nan), np.full(nc, np.nan)
        for c in np.where(ok_cell)[0]:
            s = 365 + ds[c] - 50; e = min(365 + de[c] + 50, 1095)
            A = np.cumsum(st[s:e, c] - pb[c]); k1 = int(A.argmin()); k2 = k1 + int(A[k1:].argmax())
            ons[c] = s + k1 + 1 - 365; wds[c] = s + k2 - 365
        on_r[i] = wmedian(ons, w); wd_r[i] = wmedian(wds, w)
    return on_r, wd_r


def frac_dates(D, fr_on, fr_wd, off=0, length=365):
    ny, _, nc = D.shape
    on = np.full((ny, nc), np.nan); wd = np.full((ny, nc), np.nan)
    for c0 in range(0, nc, CH):
        F = frames(D[:, :, c0:c0 + CH])[:, off:off + length]
        cum = np.cumsum(F, 1); tot = cum[:, -1:, :]
        ok = np.isfinite(tot[:, 0, :]) & (tot[:, 0, :] > 0)
        o = (cum >= fr_on * tot).argmax(1).astype("f8"); x = (cum >= fr_wd * tot).argmax(1).astype("f8")
        on[:, c0:c0 + CH] = np.where(ok, o + JUL1 + off, np.nan); wd[:, c0:c0 + CH] = np.where(ok, x + JUL1 + off, np.nan)
    return on, wd


def run_sum_series(X, n):
    cs = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(np.nan_to_num(X, nan=0.0), 0)])
    bad = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(~np.isfinite(X), 0)])
    out = np.full(X.shape, np.nan)
    s = cs[n:] - cs[:-n]; b = bad[n:] - bad[:-n]
    out[n - 1:] = np.where(b > 0, np.nan, s)
    return out


def tadross(D, T25, T20):
    ny, _, nc = D.shape
    T25 = np.broadcast_to(T25, (ny, nc)); T20 = np.broadcast_to(T20, (ny, nc))
    on = np.full((ny, nc), np.nan); wd = np.full((ny, nc), np.nan)
    for c0 in range(0, nc, CH):
        X = D[:, :, c0:c0 + CH].reshape(ny * 365, -1).astype("f8")
        s10 = run_sum_series(X, 10)
        s20 = run_sum_series(X, 20)
        f20 = np.full_like(s20, np.nan); f20[:-20] = s20[20:]
        S10 = frames(s10.reshape(ny, 365, -1)); F20 = frames(f20.reshape(ny, 365, -1))
        t25 = T25[:, None, c0:c0 + CH]; t20 = T20[:, None, c0:c0 + CH]
        hit10 = S10 >= t25
        okyr = np.isfinite(S10).all(1)
        cond = hit10 & (F20 >= t20)
        has = cond.any(1)
        o = cond.argmax(1).astype("f8")
        last = 364 - hit10[:, ::-1, :].argmax(1).astype("f8")
        good = okyr & has
        on[:, c0:c0 + CH] = np.where(good, o + JUL1, np.nan)
        wd[:, c0:c0 + CH] = np.where(good & (last >= o), last + JUL1, np.nan)
    return on, wd


def lm01_area(S, years, src):
    F = frames(S); pbar = moving(S.mean(1), years, src)
    C = np.cumsum(F - pbar[:, None], 1)
    on = np.argmin(C[:, :274], 1) + 1
    wd = np.array([o + np.argmax(c[o:]) for o, c in zip(on, C)])
    bad = ~np.isfinite(F).all(1) | ~np.isfinite(pbar)
    return np.where(bad, np.nan, on + JUL1), np.where(bad, np.nan, wd + JUL1)


def run(src):
    t0 = time.time()
    c = cells(); dom = c["dom"]; w = c["w"][dom]
    years, D = load_dom(src, dom)
    print(src, D.shape, f"loaded {time.time() - t0:.0f}s", flush=True)
    rows = []; diag = {}

    def add(name, on, wd):
        rows.append(enslib.annual_frame(REG, src, name, years, on, wd))

    on, wd = dunning(D, years, src, w, c["a2a1_ka0"][dom]); add("DUN16chk", on, wd)
    print(" dunning", f"{time.time() - t0:.0f}s", flush=True)
    for name, a, b, off, ln in (("ROF20", 0.10, 0.90, 0, 365), ("FRAC15_sens", 0.15, 0.85, 62, 242)):
        o, x = frac_dates(D, a, b, off, ln)
        add(name, wmedian_rows(o, w), wmedian_rows(x, w))
    print(" frac", f"{time.time() - t0:.0f}s", flush=True)
    th = np.load(HERE / "tad_thresholds.npz")
    T25e, T20e = th["thr25"], th["thr20"]
    o, x = tadross(D, T25e, T20e)
    add("TAD05eq", wmedian_rows(o, w), wmedian_rows(x, w))
    diag["tad_eq_fail_frac"] = np.isnan(o).mean(1)
    sz = (c["lat"][dom] <= -15) & (c["lon"][dom] >= 16) & (c["lon"][dom] <= 33)
    add("TAD05eq_SAZW_sens", wmedian_rows(o[:, sz], w[sz]), wmedian_rows(x[:, sz], w[sz]))
    o, x = tadross(D, 25.0, 20.0)
    add("TAD05raw_sens", wmedian_rows(o, w), wmedian_rows(x, w))
    diag["tad_raw_fail_frac"] = np.isnan(o).mean(1)
    nxt = np.concatenate([D[1:, :90, :], np.full((1, 90, D.shape[2]), np.nan, "f4")], 0)
    nd = (D[:, 304:, :].astype("f8").sum(1) + nxt.astype("f8").sum(1)) / 151.0
    ndm = moving(nd, years, src)
    ref = th["mod_ndjfm"]
    scl = ndm / ref[None, :]
    o, x = tadross(D, T25e[None] * scl, T20e[None] * scl)
    add("TAD05rel_sens", wmedian_rows(o, w), wmedian_rows(x, w))
    print(" tadross", f"{time.time() - t0:.0f}s", flush=True)
    S = enslib.area_mean(enslib.load(REG, src)[1], dom, c["w"])
    on, wd = lm01_area(S, years, src); add("LM01land_sens", on, wd)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(HERE / f"pdefs_{src}.csv", index=False, float_format="%.3f")
    np.savez(HERE / f"pdiag_{src}.npz", years=years, **diag)
    print(src, "done", f"{time.time() - t0:.0f}s")
    print(df.groupby("defn")[["on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]].mean().round(1).to_string(), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
