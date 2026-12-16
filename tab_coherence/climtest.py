import numpy as np
from scipy import stats
import orbit
from region_defs import wl02_window, WTS
from sigtest import neff


def lam_unwrapped(d, y, ssp):
    v = orbit.ve(int(y), ssp); lam = orbit.solar_longitude(d, int(y), ssp)
    return lam + 360 * np.round(((d - v) * 360 / orbit.YL - lam) / 360)


def clim_window(r, z, y0, y1, ssp, rng, nb=1000, lam=True):
    sel = np.where((z["years"] >= y0) & (z["years"] <= y1))[0]
    P = z[r][sel]; ok = np.isfinite(P).all((1, 2)); P = P[ok]; yrs = z["years"][sel][ok]
    n = len(P); flat = P.reshape(n, -1)
    on, wd = wl02_window(P.mean(0), WTS[r])
    cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=nb)
    reps = (cnt @ flat / n).reshape((nb,) + P.shape[1:])
    ron, rwd = wl02_window(reps, WTS[r])
    w = WTS[r] / WTS[r].sum()
    infl = n / neff((P[:, 24:55, :] @ w).mean(1))
    ve = np.mean([orbit.ve(int(y), ssp) for y in yrs])
    out = {"n_eff": n / infl}
    for v, d, rep_ in (("on", on, ron), ("wd", wd, rwd), ("len", wd - on, rwd - ron)):
        var = np.nanvar(rep_, ddof=1) * infl
        if not lam:
            out[v] = dict(dVE=d - ve if v != "len" else d, lam=np.nan, var=var, rate=1.0)
        elif v == "len":
            out[v] = dict(dVE=d, lam=np.mean([lam_unwrapped(wd, y, ssp) - lam_unwrapped(on, y, ssp) for y in yrs]),
                          var=var, rate=1.0)
        else:
            out[v] = dict(dVE=d - ve, lam=np.mean([lam_unwrapped(d, y, ssp) for y in yrs]), var=var,
                          rate=np.mean([lam_unwrapped(d + 1, y, ssp) - lam_unwrapped(d, y, ssp) for y in yrs]))
    return out


def clim_test(A, B):
    res = {}
    for v in ("on", "wd", "len"):
        qa, qb = A[v]["var"], B[v]["var"]
        se = np.sqrt(qa + qb)
        dof = (qa + qb) ** 2 / (qa ** 2 / (A["n_eff"] - 1) + qb ** 2 / (B["n_eff"] - 1)) if se > 0 else np.nan
        for fr in ("dVE", "lam"):
            d = B[v][fr] - A[v][fr]
            if fr == "lam":
                k = ["on", "wd"] if v == "len" else [v]
                sef = se * np.mean([X[q]["rate"] for X in (A, B) for q in k])
            else:
                sef = se
            p = float(2 * stats.t.sf(abs(d) / sef, dof)) if sef > 0 else (1.0 if d == 0 else 0.0)
            res[f"{v}_{fr}"] = (d, sef, p)
    return res
