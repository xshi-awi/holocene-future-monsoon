#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DU = ROOT / "data_unified"
sys.path.insert(0, str(DU)); sys.path.insert(0, str(ROOT / "data_regdef"))
from unified import LAT, LON, NY, NX, SH2D, W2D, FRAME_OFF, REGIONS, region_box
from orbit import ve

mk = np.load(DU / "ref" / "masks.npz")
PRIMARY, B17OK = mk["primary"], mk["b17ok"]
VARS = {"on": "b17on", "wd": "b17wd", "rain": None, "rx1day": "rx1day", "r95ptot": "r95ptot", "cdd": "cdd"}
PCT = {"rain", "rx1day"}
MIN_MEAN = {"rain": 0.1, "rx1day": 1.0}
SRC = {"holo": ("out_holo", "summer_holo.npz", False),
       "fut585": ("out_fut_ssp585", "summer_fut_ssp585.npz", True),
       "fut245": ("out_fut_ssp245", "summer_fut_ssp245.npz", True)}


def load(src, var):
    d, fs, ssp = SRC[src]
    if var == "rain":
        z = np.load(HERE / fs)
        return z["years"], z["rain"].astype("f4")
    ys, out = [], []
    for f in sorted((DU / d).glob("local_*.npz")):
        z = np.load(f)
        ys.append(z["years"]); a = z[VARS[var]].astype("f4")
        if var in ("on", "wd"):
            a[a == -999] = np.nan
        out.append(a)
    ys = np.concatenate(ys); a = np.concatenate(out, 0)
    if var in ("on", "wd"):
        vey = np.array([ve(int(y), ssp) for y in ys], "f4")
        a = a + FRAME_OFF[None].astype("f4") - vey[:, None, None]
    return ys, a


def trend(x, Y, per, chunk=2048):
    T, N = Y.shape
    adj = (np.diff(x) == 1)[:, None]
    res = {k: np.full(N, np.nan) for k in ("b", "t", "p", "n", "neff")}
    for s in range(0, N, chunk):
        y = Y[:, s:s + chunk].astype("f8")
        M = np.isfinite(y); n = M.sum(0).astype("f8")
        with np.errstate(invalid="ignore", divide="ignore"):
            xm = (M * x[:, None]).sum(0) / n
            ym = np.where(M, y, 0).sum(0) / n
            dx = np.where(M, x[:, None] - xm, 0.0)
            dy = np.where(M, y - ym, 0.0)
            sxx = (dx * dx).sum(0)
            b = (dx * dy).sum(0) / sxx
            e = np.where(M, dy - b * dx, 0.0)
            sse = (e * e).sum(0)
            pair = adj & M[1:] & M[:-1]
            r1 = ((e[1:] * e[:-1] * pair).sum(0) / pair.sum(0)) / (sse / n)
            ne = np.where(r1 > 0, n * (1 - r1) / (1 + r1), n)
            ne = np.clip(ne, 3, np.maximum(n, 3))
            se = np.sqrt(sse / (ne - 2) / sxx)
            t = b / se
        p = 2 * stats.t.sf(np.abs(t), ne - 2)
        bad = n < 0.5 * T
        for k, v in (("b", b * per), ("t", t), ("p", p), ("n", n), ("neff", ne)):
            res[k][s:s + chunk] = np.where(bad, np.nan, v)
    return res


def main():
    out = dict(lat=LAT, lon=LON, primary=PRIMARY, b17ok=B17OK)
    for var in VARS:
        yh, ah = load("holo", var)
        ka0 = np.nanmean(ah[(yh >= 9701) & (yh <= 9800)], 0)
        out[f"ka0_{var}"] = ka0.astype("f4")
        scale = np.ones((NY, NX))
        if var in PCT:
            scale = np.where(ka0 >= MIN_MEAN[var], 100.0 / ka0, np.nan)
        for src in SRC:
            if src == "holo":
                ys, a = yh, ah
                sel = (ys >= 1500) & (ys <= 9800) & (ys != 1502) & ~((ys >= 1600) & (ys <= 1700))
                per = 1000.0
            else:
                ys, a = load(src, var)
                sel = (ys >= 2015) & (ys <= 2099)
                per = 100.0
            x = ys[sel].astype("f8")
            r = trend(x, a[sel].reshape(sel.sum(), -1), per)
            out[f"{src}_{var}"] = (r["b"].reshape(NY, NX) * scale).astype("f4")
            out[f"{src}_{var}_t"] = r["t"].reshape(NY, NX).astype("f4")
            out[f"{src}_{var}_p"] = r["p"].reshape(NY, NX).astype("f4")
            out[f"{src}_{var}_n"] = np.nan_to_num(r["n"].reshape(NY, NX)).astype("i2")
            out[f"{src}_{var}_neff"] = r["neff"].reshape(NY, NX).astype("f4")
            print(src, var, "years", int(sel.sum()), flush=True)
            del a
        del ah
    np.savez_compressed(HERE / "trends.npz", **out)

    doms = {"NH": PRIMARY & ~SH2D, "SH": PRIMARY & SH2D}
    for rg in REGIONS:
        doms[rg] = PRIMARY & region_box(rg)
    rows = []
    for var in VARS:
        for src in SRC:
            b, p, n = out[f"{src}_{var}"], out[f"{src}_{var}_p"], out[f"{src}_{var}_n"]
            nT = 8199 if src == "holo" else 85
            for dn, dm in doms.items():
                for sub, m in (("primary", dm), ("primary_b17ok", dm & B17OK)) if var in ("on", "wd") else \
                        (("primary", dm),):
                    ok = m & np.isfinite(b)
                    w = W2D[ok]
                    rows.append(dict(var=var, period=src, domain=dn, cells=sub,
                                     unit=("%/kyr" if var in PCT else "pp/kyr" if var == "r95ptot" else "d/kyr")
                                     if src == "holo" else
                                     ("%/100yr" if var in PCT else "pp/100yr" if var == "r95ptot" else "d/100yr"),
                                     mean=float((b[ok] * w).sum() / w.sum()) if ok.any() else np.nan,
                                     frac_pos=float(w[b[ok] > 0].sum() / w.sum()) if ok.any() else np.nan,
                                     frac_sig05=float(w[p[ok] < 0.05].sum() / w.sum()) if ok.any() else np.nan,
                                     ncell=int(ok.sum()), ncell_dom=int(m.sum()),
                                     min_years_frac=float(n[ok].min() / nT) if ok.any() else np.nan))
    pd.DataFrame(rows).to_csv(HERE / "trend_summary.csv", index=False, float_format="%.4g")
    print("ALL DONE")


if __name__ == "__main__":
    main()
