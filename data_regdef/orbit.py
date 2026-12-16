import datetime as dt
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
YL = 365.2422
MAR0 = 78.41 - 0.0078 * (1900 - 1987) + 0.25 * (1900 % 4)


def leap(y):
    return (y % 4 == 0 and y % 100 != 0) or y % 400 == 0


def ve_echam(y):
    d0 = (dt.date(y, 1, 1) - dt.date(1900, 1, 1)).days
    k = np.round((d0 + 79 - MAR0) / YL)
    return MAR0 + k * YL - d0 - (1 if leap(y) else 0)


def ve_meeus(y):
    Y = (y - 2000) / 1000
    jde = 2451623.80984 + 365242.37404 * Y + 0.05169 * Y ** 2 - 0.00411 * Y ** 3 - 0.00057 * Y ** 4
    return jde - (dt.date(y, 1, 1).toordinal() + 1721424.5) - (1 if leap(y) else 0)


def _M(nu, e):
    E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
    return E - e * np.sin(E)


def t_after_ve(lam, e, lp):
    return ((_M(np.deg2rad(lam - lp), e) - _M(np.deg2rad(-lp), e)) % (2 * np.pi)) / (2 * np.pi) * YL


def _century_orbits():
    rows = [l.split() for l in open(HERE / "toa_global_monthly_holo.txt") if not l.startswith("#")]
    yr = np.array([int(r[0].split("-")[0]) for r in rows])
    mo = np.array([int(r[0].split("-")[-2]) for r in rows])
    val = np.array([float(r[1]) for r in rows])
    mdays = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    mid = np.cumsum(mdays) - mdays / 2
    out = {}
    for cs in range(1500, 9800, 100):
        ce = cs + 99 if cs < 9700 else 9800
        sel = (yr >= cs) & (yr <= ce)
        g = np.array([val[sel & (mo == m)].mean() for m in range(1, 13)])
        x = 2 * np.pi * mid / 365.0
        A = np.column_stack([np.ones(12), np.cos(x), np.sin(x), np.cos(2 * x), np.sin(2 * x)])
        c = np.linalg.lstsq(A, g, rcond=None)[0]
        e = np.hypot(c[1], c[2]) / 0.98862 / c[0] / 2
        tp = (np.arctan2(c[2], c[1]) * 365.0 / (2 * np.pi)) % 365.0
        ve = np.mean([ve_echam(y) for y in range(cs, ce + 1)])
        f = lambda lp: (ve + t_after_ve(lp, e, lp) - tp + YL / 2) % YL - YL / 2
        g_ = np.arange(0, 360, 2.0); v = [f(q) for q in g_]
        lp = next(brentq(f, g_[i], g_[i + 1]) for i in range(len(g_) - 1)
                  if np.sign(v[i]) != np.sign(v[i + 1]) and abs(v[i]) < 30)
        out[cs + 50] = (e, lp)
    return out


_CO = None


def orbit_params(y, ssp):
    global _CO
    if ssp:
        return 0.016724 - 4.2e-7 * (y - 1950), 282.157 + 0.01720 * (y - 1950)
    if _CO is None:
        _CO = _century_orbits()
    c = np.array(sorted(_CO)); e = np.array([_CO[k][0] for k in c]); lp = np.unwrap(np.deg2rad([_CO[k][1] for k in c]))
    return float(np.interp(y, c, e)), float(np.rad2deg(np.interp(y, c, lp)) % 360)


def ve(y, ssp):
    return ve_meeus(y) if ssp else ve_echam(y)


def solar_longitude(day, y, ssp):
    yy = y + int(day // 365); dd = day % 365
    e, lp = orbit_params(min(yy, 2100) if ssp else min(yy, 9800), ssp)
    t = (dd + 0.5 - ve(yy, ssp)) % YL
    if t < 1e-6 or t > YL - 1e-6:
        return 0.0
    return brentq(lambda L: t_after_ve(L, e, lp) - t, 0.0, 360 - 1e-7)
