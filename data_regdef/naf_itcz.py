import numpy as np
from scipy.interpolate import CubicSpline


def run10(x, axis=0):
    k = np.ones(10) / 10
    return np.apply_along_axis(lambda v: np.convolve(v, k, "same"), axis, x)


def eof_lat(clim, wlat, wland):
    x = run10(clim, 0)[59:304]
    x = x - x.mean(0)
    C = x.T @ x
    ev, evec = np.linalg.eigh(C)
    e1 = evec[:, -1]
    if e1[np.abs(e1).argmax()] < 0:
        e1 = -e1
    full = np.full(wland.shape, np.nan); full[wland] = e1
    prof = np.nanmean(full, 1)
    ok = np.isfinite(prof)
    la, pr = wlat[ok][::-1], prof[ok][::-1]
    g = np.arange(la[0], la[-1], 0.05)
    return float(g[np.argmax(CubicSpline(la, pr)(g))]), float(ev[-1] / ev.sum())


def band_at(rows, wlat, lat):
    la = wlat[::-1]; r = rows[..., ::-1]
    j = int(np.clip(np.searchsorted(la, lat) - 1, 0, len(la) - 2))
    w = (lat - la[j]) / (la[j + 1] - la[j])
    return (1 - w) * r[..., j] + w * r[..., j + 1]


ON_WIN = (142, 198)
VE_SLICE = 78.5175


def f10(pr):
    return np.convolve(pr, np.ones(10) / 10, "same")


def onset_U(f, shift=0):
    d = np.arange(ON_WIN[0], ON_WIN[1] + 1) + int(shift)
    return int(d[np.argmax(f[d + 20] - f[d])])


def onset_P(f):
    return 151 + int(np.diff(f[151:213]).argmax())


def withdrawal(f, on):
    run = 0
    for i, b in enumerate(f[on:] < 2.0):
        run = run + 1 if b else 0
        if run >= 20:
            return on + i - 19
    return np.nan


def onset_withdrawal(pr):
    f = f10(pr)
    on = onset_U(f)
    return on, withdrawal(f, on)


def variants(pr, ve_shift):
    f = f10(pr)
    on_v = onset_U(f, ve_shift); on_p = onset_P(f)
    return on_v, withdrawal(f, on_v), on_p, withdrawal(f, on_p)
