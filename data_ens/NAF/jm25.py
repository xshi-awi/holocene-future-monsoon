#!/usr/bin/env python3
import sys
import numpy as np, pandas as pd
import naf_common as N
from naf_common import E

NMEM = 101
HALF = 31


def run(src, chunk=40, seed=20261115):
    years = N.years(src); D = N.sub(src, N.DOM_MAIN); w = N.W[N.DOM_MAIN]
    ny, _, nc = D.shape
    pbar = E.moving(np.nanmean(D, 1), years, src)
    rng = np.random.default_rng(seed)
    on_e = np.full((ny, nc), np.nan); wd_e = on_e.copy(); on_0 = on_e.copy(); wd_0 = on_e.copy()
    pad = np.full((1, 365, nc), np.nan, "f4")
    Dp = np.concatenate([pad, D, pad], 0)
    for i0 in range(0, ny, chunk):
        i1 = min(i0 + chunk, ny); n = i1 - i0
        cur = Dp[i0 + 1:i1 + 1]
        prv = Dp[i0:i1].copy(); nxt = Dp[i0 + 2:i1 + 2].copy()
        badp = ~np.isfinite(prv).all((1, 2)); badn = ~np.isfinite(nxt).all((1, 2))
        prv[badp] = cur[badp]; nxt[badn] = cur[badn]
        cat = np.concatenate([prv, cur, nxt], 1).astype("f8")
        pb = pbar[i0:i1][:, None, :]
        sum_on = np.zeros((n, nc)); sum_wd = np.zeros((n, nc)); cnt = np.zeros((n, nc))
        base = 365 + np.arange(365)[None, :, None]
        for k in range(NMEM):
            if k == 0:
                x = cat[:, 365:730]
            else:
                idx = base + rng.integers(-HALF, HALF + 1, size=(n, 365, nc))
                x = np.take_along_axis(cat, idx, 1)
            Dn = np.cumsum(x - pb, 1)
            a = Dn.argmin(1).astype(float); b = Dn.argmax(1).astype(float)
            good = (b > a) & np.isfinite(Dn[:, -1])
            if k == 0:
                on_0[i0:i1] = np.where(good, a, np.nan); wd_0[i0:i1] = np.where(good, b, np.nan)
            sum_on += np.where(good, a, 0); sum_wd += np.where(good, b, 0); cnt += good
        with np.errstate(invalid="ignore"):
            on_e[i0:i1] = np.where(cnt >= NMEM // 2, sum_on / cnt, np.nan)
            wd_e[i0:i1] = np.where(cnt >= NMEM // 2, sum_wd / cnt, np.nan)
        bad = ~np.isfinite(cur).all((1, 2))
        for arr in (on_e, wd_e, on_0, wd_0):
            arr[i0:i1][bad] = np.nan
    f1 = E.annual_frame("NAF", src, "JM25", years, N.wmedian_rows(on_e, w), N.wmedian_rows(wd_e, w))
    f0 = E.annual_frame("NAF", src, "LM01grid_sens", years, N.wmedian_rows(on_0, w), N.wmedian_rows(wd_0, w))
    df = pd.concat([f1, f0], ignore_index=True)
    df.to_csv(N.HERE / f"jm25_annual_{src}.csv", index=False, float_format="%.3f")
    print(src, df.groupby("defn")[["on_dVE", "wd_dVE", "len"]].mean().round(1).to_string())


if __name__ == "__main__":
    for s in (sys.argv[1:] or N.SRCS):
        run(s)
