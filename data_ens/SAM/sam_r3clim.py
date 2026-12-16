#!/usr/bin/env python3
import sys
import numpy as np, pandas as pd
from scipy import stats
from samlib import HERE, REG, enslib, domains
sys.path.insert(0, str(HERE.parent.parent / "data_unified"))
from sigtest import neff
from unified import wmedian, LAT, LON, NY, NX

rng = np.random.default_rng(20261115)
ROOT = HERE.parent.parent


def zw08_sh(clim):
    sh = clim.shape
    pent = clim.reshape(sh[:-2] + (73, 5, sh[-1])).mean(-2)
    cf = np.fft.rfft(pent, axis=-2); cf[..., 13:, :] = 0
    r = np.fft.irfft(cf, n=73, axis=-2)
    rjul = r[..., 36:42, :].mean(-2)
    rf = np.roll(r, -36, axis=-2)
    wet = (rf - rjul[..., None, :]) >= 5.0
    has = wet.any(-2)
    on = wet.argmax(-2)
    peak = rf.argmax(-2)
    p = np.arange(73).reshape((1,) * (rf.ndim - 2) + (73, 1))
    after = (p > np.expand_dims(peak, -2)) & ~wet
    wd = after.argmax(-2)
    return (np.where(has, on * 5 + 2 + 181.0, np.nan), np.where(has & after.any(-2), wd * 5 + 2 + 181.0, np.nan))


def wmed_rows(D, w):
    return np.array([wmedian(r, w) for r in D])


def window(src, yrs, cells, w, nb=1000):
    years, g, _ = enslib.load(REG, src)
    idx = np.where(np.isin(years, yrs))[0]
    P = np.asarray(g[idx][:, :, cells], "f8")
    ok = np.isfinite(P).all((1, 2)); P = P[ok]; yy = years[idx][ok]
    n = len(P)
    on, wd = zw08_sh(P.mean(0)[None])
    on, wd = wmedian(on[0], w), wmedian(wd[0], w)
    flat = P.reshape(n, -1)
    rons, rwds = [], []
    for b0 in range(0, nb, 200):
        cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=200)
        reps = (cnt @ flat / n).reshape((200,) + P.shape[1:])
        a, b = zw08_sh(reps)
        rons.append(wmed_rows(a, w)); rwds.append(wmed_rows(b, w))
    ron, rwd = np.concatenate(rons), np.concatenate(rwds)
    am = P @ (w / w.sum())
    nxt = {y: i for i, y in enumerate(yy)}
    ndjfm = np.array([np.r_[am[i, 304:], am[nxt[y + 1], :90]].mean() if (y + 1) in nxt else np.nan
                      for i, y in enumerate(yy)])
    ne = neff(ndjfm)
    infl = n / ne
    ve = np.mean(enslib.ve(yy, src))
    out = {"n": n, "n_eff": ne}
    for v, dd, rep in (("on_dVE", on - ve, ron), ("wd_dVE", wd - ve, rwd), ("len", wd - on, rwd - ron)):
        out[v] = (dd, np.nanvar(rep, ddof=1) * infl)
    return out


def test(A, B, v):
    (da, qa), (db, qb) = A[v], B[v]
    se = np.sqrt(qa + qb)
    dof = (qa + qb) ** 2 / (qa ** 2 / (A["n_eff"] - 1) + qb ** 2 / (B["n_eff"] - 1)) if se > 0 else np.nan
    d = db - da
    p = float(2 * stats.t.sf(abs(d) / se, dof)) if se > 0 else (1.0 if d == 0 else 0.0)
    return dict(delta=d, se=se, p=p, neff_ref=A["n_eff"], neff_new=B["n_eff"], mean_ref=da, mean_new=db)


def wkey(wname, src):
    return wname if src == "holo" else f"{wname}_{src[4:]}"


def wyears(wname):
    _, a, b = enslib.WIN[wname]
    return np.arange(a, b + 1)


def main():
    c = dict(np.load(HERE.parent / f"cells_{REG}.npz")); d = domains(c)
    cells = d["sector_b17"]; w = c["w"][cells]
    todo = [("ka75", "holo", wyears("ka75")), ("ka0", "holo", wyears("ka0")),
            ("early33", "holo", enslib.H33_EARLY), ("late33", "holo", enslib.H33_LATE)]
    for s in ("fut_ssp585", "fut_ssp245"):
        todo += [(wkey("recent", s), s, wyears("recent")), (wkey("fut", s), s, wyears("fut"))]
    todo += [("ka80", "holo", wyears("ka80"))]
    W = {k: window(src, yrs, cells, w) for k, src, yrs in todo}
    per = {p: (wkey(wa, sa), wkey(wb, sb)) for p, (wa, sa, wb, sb) in enslib.PERIODS.items()}
    per["holo33"] = ("late33", "early33")
    rows = []
    for p, (a, b) in per.items():
        for v in ("on_dVE", "wd_dVE", "len"):
            rows.append(dict(defn="exist_R3", kind="clim", period=p, var=v, **test(W[a], W[b], v)))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "r3clim.csv", index=False, float_format="%.4g")
    print(df.round(2).to_string())
    rf = np.load(ROOT / "data_unified/ref/ref_fields.npz")
    for key, wk, yrs, src in (("ka0", "ka0", wyears("ka0"), "holo"), ("ka75", "ka75", wyears("ka75"), "holo"),
                              ("ka80", "ka80", wyears("ka80"), "holo"),
                              ("fut585", "fut_ssp585", wyears("fut"), "fut_ssp585")):
        if f"zwon_{key}" not in rf.files:
            print(f"check {key}: not stored in ref_fields.npz; here {W[wk]['on_dVE'][0]:.1f} {W[wk]['wd_dVE'][0]:.1f}")
            continue
        on = wmedian(rf[f"zwon_{key}"][c["iy"][cells], c["ix"][cells]] + 181.0, w)
        wd = wmedian(rf[f"zwwd_{key}"][c["iy"][cells], c["ix"][cells]] + 181.0, w)
        ve = np.mean(enslib.ve(yrs, src))
        print(f"check {key}: stored on/wd dVE {on - ve:.1f} {wd - ve:.1f}; here {W[wk]['on_dVE'][0]:.1f} {W[wk]['wd_dVE'][0]:.1f}")


if __name__ == "__main__":
    main()
