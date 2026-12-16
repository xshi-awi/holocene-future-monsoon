import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified")); sys.path.insert(0, str(ROOT / "data_regdef"))
import orbit
import sigtest

SRCS = ("holo", "fut_ssp585", "fut_ssp245")
WIN = {"ka80": ("holo", 1750, 1850), "ka75": ("holo", 2150, 2250), "ka0": ("holo", 9701, 9800),
       "recent": ("fut", 1985, 2014), "fut": ("fut", 2070, 2099)}
EXCL_FUT = (1951, 1952, 2100)
PERIODS = {
    "holo": ("ka0", "holo", "ka80", "holo"),
    "holo75": ("ka0", "holo", "ka75", "holo"),
    "fut585": ("ka0", "holo", "fut", "fut_ssp585"),
    "fut245": ("ka0", "holo", "fut", "fut_ssp245"),
    "hist": ("ka0", "holo", "recent", "fut_ssp585"),
    "fut585r": ("recent", "fut_ssp585", "fut", "fut_ssp585"),
    "fut245r": ("recent", "fut_ssp245", "fut", "fut_ssp245"),
}
NH = ("SAS", "EAS", "WNP", "NAF", "NAM"); SH = ("SAM", "SAF", "AUS")
DEC33 = [3560, 4440, 4520, 4540, 4550, 4560, 4570, 4580, 5530, 5550, 5560, 5570, 5580, 6530, 6550, 6560, 6570,
         6580, 6590, 6600, 7540, 7560, 7570, 7580, 7590, 7600, 8540, 8560, 8570, 8580, 8590, 8600, 9690]
H33_EARLY = np.concatenate([np.arange(d, d + 10) for d in DEC33[:8]])
H33_LATE = np.concatenate([np.arange(d, d + 10) for d in DEC33[-7:]])


def is_ssp(src):
    return src != "holo"


def load(reg, src):
    years = np.load(HERE / f"years_{src}.npy")
    g = np.load(HERE / f"grid_{reg}_{src}.npy", mmap_mode="r")
    c = dict(np.load(HERE / f"cells_{reg}.npz"))
    return years, g, c


def area_mean(g, sel, w):
    ww = (w * sel).astype("f8"); ww /= ww.sum()
    out = np.empty(g.shape[:2])
    for i0 in range(0, g.shape[0], 500):
        out[i0:i0 + 500] = np.asarray(g[i0:i0 + 500][:, :, sel], "f8") @ ww[sel]
    return out


def frame_jul(a):
    a = np.asarray(a, "f8")
    nxt = np.concatenate([a[1:], np.full((1,) + a.shape[1:], np.nan)], 0)
    return np.concatenate([a[:, 181:], nxt[:, :181]], 1)


JUL1 = 181


def moving(arr, years, src):
    W = 50 if src == "holo" else 15
    bad = np.zeros(len(years), bool) if src == "holo" else (np.isin(years, EXCL_FUT) | (np.asarray(years) < 1951))
    a = np.array(arr, "f8"); ok = np.isfinite(a) & ~bad.reshape((-1,) + (1,) * (a.ndim - 1))
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(np.where(ok, a, 0), 0)])
    cn = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(ok, 0)])
    lo = np.searchsorted(years, years - W); hi = np.searchsorted(years, years + W, side="right")
    with np.errstate(invalid="ignore"):
        return (cs[hi] - cs[lo]) / (cn[hi] - cn[lo])


def ve(years, src):
    return np.array([orbit.ve(int(y), is_ssp(src)) for y in years])


def solar_lon(dates, years, src):
    v = ve(years, src); out = np.full(len(dates), np.nan)
    for i, (d, y) in enumerate(zip(dates, years)):
        if np.isfinite(d):
            lam = orbit.solar_longitude(d, int(y), is_ssp(src))
            out[i] = lam + 360 * np.round(((d - v[i]) * 360 / orbit.YL - lam) / 360)
    return out


def annual_frame(reg, src, defname, years, on, wd, kind="yearly", lam=False):
    on = np.asarray(on, "f8"); wd = np.asarray(wd, "f8"); v = ve(years, src)
    df = pd.DataFrame(dict(year=np.asarray(years, int), src=src, region=reg, defn=defname, kind=kind,
                           on_cal=on, wd_cal=wd, on_dVE=on - v, wd_dVE=wd - v, len=wd - on))
    if src != "holo":
        df.loc[df.year < 1951, ["on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]] = np.nan
    if lam:
        df["on_lam"] = solar_lon(on, years, src); df["wd_lam"] = solar_lon(wd, years, src)
    return df


def window(df, wname, src):
    _, a, b = WIN[wname]
    return df[(df.src == src) & (df.year >= a) & (df.year <= b)].sort_values("year")


def deltas(df, cols=("on_dVE", "wd_dVE", "len")):
    rows = []
    for d, g in df.groupby("defn"):
        kind = g.kind.iloc[0]
        for per, (wa, sa, wb, sb) in PERIODS.items():
            A, B = window(g, wa, sa), window(g, wb, sb)
            rows += _rows(d, kind, per, A, B, cols)
        h = g[g.src == "holo"]
        rows += _rows(d, kind, "holo33", h[h.year.isin(H33_LATE)].sort_values("year"),
                      h[h.year.isin(H33_EARLY)].sort_values("year"), cols)
    return pd.DataFrame(rows)


def _rows(d, kind, per, A, B, cols):
    rows = []
    for c in cols:
        if c not in A or len(A) == 0 or len(B) == 0:
            continue
        r = sigtest.welch_neff(A[c].values, B[c].values)
        if kind == "clim":
            r.update(se=np.nan, p=np.nan)
        rows.append(dict(defn=d, kind=kind, period=per, var=c, delta=r["delta"], se=r["se"], p=r["p"],
                         neff_ref=r["neff_a"], neff_new=r["neff_b"],
                         mean_ref=np.nanmean(A[c]), mean_new=np.nanmean(B[c])))
    return rows


def outdir(reg):
    p = HERE / reg; p.mkdir(exist_ok=True); return p
