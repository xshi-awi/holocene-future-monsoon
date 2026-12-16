import numpy as np
from scipy import stats


def lag1(x):
    x = np.asarray(x, float)
    xa = x - np.nanmean(x)
    den = np.nansum(xa * xa)
    return np.nansum(xa[1:] * xa[:-1]) / den if den > 0 else np.nan


def neff(x, r1=None):
    x = np.asarray(x, float); n = int(np.isfinite(x).sum())
    r = lag1(x) if r1 is None else r1
    if not np.isfinite(r) or r <= 0:
        return float(n)
    return float(np.clip(n * (1 - r) / (1 + r), 2, max(n, 2)))


def welch_neff(a, b, independent=False):
    a = np.asarray(a, float); b = np.asarray(b, float)
    fa, fb = a[np.isfinite(a)], b[np.isfinite(b)]
    out = dict(delta=np.nan, se=np.nan, dof=np.nan, p=np.nan, neff_a=np.nan, neff_b=np.nan)
    if len(fa) < 3 or len(fb) < 3:
        return out
    na = float(len(fa)) if independent else neff(a)
    nb = float(len(fb)) if independent else neff(b)
    va, vb = fa.var(ddof=1), fb.var(ddof=1)
    d = fb.mean() - fa.mean()
    qa, qb = va / na, vb / nb
    se = np.sqrt(qa + qb)
    out.update(delta=d, se=se, neff_a=na, neff_b=nb)
    if se == 0:
        out.update(dof=np.nan, p=1.0 if d == 0 else 0.0)
        return out
    dof = (qa + qb) ** 2 / (qa ** 2 / (na - 1) + qb ** 2 / (nb - 1))
    out.update(dof=dof, p=float(2 * stats.t.sf(abs(d) / se, dof)))
    return out
