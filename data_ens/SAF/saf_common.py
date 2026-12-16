import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ENS = HERE.parent; ROOT = ENS.parent
sys.path.insert(0, str(ENS))
import enslib

REG = "SAF"
JUL1 = enslib.JUL1


def cells():
    c = dict(np.load(ENS / f"cells_{REG}.npz"))
    inbox = (c["lat"] >= -30) & (c["lat"] < 0) & (c["lon"] >= 10) & (c["lon"] < 50)
    c["dom"] = c["regdef"].astype(bool)
    c["ubox"] = inbox & c["primary"].astype(bool)
    c["ub17"] = c["ubox"] & c["b17ok"].astype(bool)
    RF = np.load(ROOT / "data_unified/ref/ref_fields.npz")
    c["a2a1_ka0"] = RF["a2a1_ka0"][c["iy"], c["ix"]]
    return c


def wmedian(vals, w):
    ok = np.isfinite(vals)
    if ok.sum() == 0:
        return np.nan
    v, ww = vals[ok], w[ok]
    o = np.argsort(v)
    cs = np.cumsum(ww[o])
    return float(v[o][np.searchsorted(cs, 0.5 * cs[-1])])


def wmedian_rows(M, w, min_frac=0.5):
    out = np.full(M.shape[0], np.nan)
    wt = w.sum()
    for i in range(M.shape[0]):
        ok = np.isfinite(M[i])
        if ok.any() and w[ok].sum() >= min_frac * wt:
            out[i] = wmedian(M[i], w)
    return out


def load_dom(src, sel):
    years, g, _ = enslib.load(REG, src)
    idx = np.where(sel)[0]
    out = np.empty((g.shape[0], 365, len(idx)), "f4")
    for i0 in range(0, g.shape[0], 500):
        out[i0:i0 + 500] = np.asarray(g[i0:i0 + 500][:, :, idx], "f4")
    return years, out


def frames(D):
    return enslib.frame_jul(D)


def moving(arr, years, src):
    return enslib.moving(arr, years, src)
