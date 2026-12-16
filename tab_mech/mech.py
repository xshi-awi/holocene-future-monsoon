#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import REGIONS, region_box, LAT, LON, W2D
REG = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]; SH = {"SAM", "SAF", "AUS"}
MK = np.load(ROOT / "data_unified/ref/masks.npz")["primary"]
MB = ROOT / "data_mb"; KEYS = ["ka0", "ka80", "ka75", "recent", "fut585", "fut245"]
MID = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])


def wmean(a, m):
    w = W2D * m; return (a * w).sum((-2, -1)) / w.sum()


def lonmask(c, d):
    return ((LON >= c) | (LON < d)) if c > d else ((LON >= c) & (LON < d))


def harm1(x, sh):
    t = (MID - (181 if sh else 0)) % 365
    c = np.exp(-2j * np.pi * t / 365) @ (x - x.mean()) * 2 / 12
    return (np.angle(np.conj(c)) * 365 / (2 * np.pi)) % 365, abs(c)


def monthly_budget():
    rows = []
    for per in ["holo", "holo75", "ev82", "fut585", "fut245", "hist", "fut585r", "fut245r"]:
        f = MB / f"maps_{per}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        for r in REG:
            m = region_box(r) & MK
            for k in range(12):
                row = dict(period=per, region=r, month=k + 1)
                for t in ("dP", "dE", "dTH", "dDY", "dNL", "dSRF", "dTE", "P_ref"):
                    row[t] = float(wmean(z[t][k], m))
                rows.append(row)
    return pd.DataFrame(rows)


def phases():
    rows = []
    for key in KEYS:
        f = MB / f"clim/{key}.nc"
        if not f.exists():
            continue
        C = xr.open_dataset(f)
        lev = C.plev.values; sel = (lev >= 20000) & (lev <= 60000)
        tt = C.t.values[:, sel].mean(1)
        u850 = C.u.values[:, list(lev).index(85000)]
        pr = C.pr.values
        for r in REG:
            a, b, c, d = REGIONS[r]
            m = region_box(r) & MK
            box = region_box(r)
            eq = ((LAT >= -10) & (LAT < 10))[:, None] & lonmask(c, d)[None, :]
            ttc = wmean(tt, box) - wmean(tt, eq)
            sh = r in SH
            row = dict(window=key, region=r)
            for name, x in (("pr", wmean(pr, m)), ("ttc", ttc), ("u850", wmean(u850, box))):
                ph, amp = harm1(np.asarray(x, float), sh)
                row[f"{name}_phase"] = ph; row[f"{name}_amp"] = amp; row[f"{name}_mean"] = float(np.mean(x))
            rows.append(row)
    return pd.DataFrame(rows)


def insolation():
    a = xr.open_dataset(MB / "win/ka80_2d.nc").srad0d.values.squeeze()
    b = xr.open_dataset(MB / "win/ka0_2d.nc").srad0d.values.squeeze()
    d = (a - b).mean(-1)
    rows = []
    for k in range(12):
        for j, la in enumerate(LAT):
            if abs(la) <= 40:
                rows.append(dict(month=k + 1, lat=float(la), d_srad0d=float(d[k, j]), ka0=float(b[k, j].mean())))
    return pd.DataFrame(rows)


def itcz():
    SECT = {"Africa": (340, 40), "Asia": (60, 150), "America": (250, 320), "Australasia": (100, 160)}
    rows = []
    sel = np.abs(LAT) <= 30
    for key in KEYS:
        f = MB / f"clim/{key}.nc"
        if not f.exists():
            continue
        pr = xr.open_dataset(f).pr.values
        for s, (c, d) in SECT.items():
            lm = lonmask(c, d)
            p = pr[:, sel][:, :, lm].mean(-1)
            w = np.cos(np.deg2rad(LAT[sel]))
            for k in range(12):
                rows.append(dict(window=key, sector=s, month=k + 1,
                                 centroid=float((p[k] * w * LAT[sel]).sum() / (p[k] * w).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    B = monthly_budget(); B.to_csv(HERE / "monthly_budget.csv", index=False, float_format="%.4f")
    P = phases(); P.to_csv(HERE / "phase.csv", index=False, float_format="%.3f")
    insolation().to_csv(HERE / "insolation.csv", index=False, float_format="%.3f")
    itcz().to_csv(HERE / "itcz.csv", index=False, float_format="%.3f")
    print(P.round(1).to_string())
