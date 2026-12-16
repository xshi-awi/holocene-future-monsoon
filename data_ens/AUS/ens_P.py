#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import enslib as E
from sigtest import neff

REG = "AUS"; SEP1 = 243; JUL1 = 181; SEASON = 242
SRC_UNI = {"holo": "holo", "fut_ssp585": "ssp585", "fut_ssp245": "ssp245"}


def wmed(V, w, ok=None):
    ok = np.isfinite(V) | np.isinf(V) if ok is None else ok
    ok = ok & ~np.isnan(V)
    Vs = np.where(ok, V, np.inf); o = np.argsort(Vs, 1, kind="stable")
    vs = np.take_along_axis(Vs, o, 1); ws = np.take_along_axis(np.where(ok, w[None], 0.0), o, 1)
    c = np.cumsum(ws, 1); tot = c[:, -1]
    k = np.argmax(c >= 0.5 * tot[:, None], 1)
    r = vs[np.arange(len(V)), k]
    r[tot <= 0] = np.nan
    r[np.isinf(r)] = np.nan
    return r


def shift_next(a):
    return np.concatenate([a[1:], np.full((1,) + a.shape[1:], np.nan)], 0)


def frame(a, start, length=365):
    a = np.asarray(a, "f8"); n1 = shift_next(a); n2 = shift_next(n1)
    full = np.concatenate([a, n1, n2], 1)
    return full[:, start:start + length]


def read_cells(g, sel):
    idx = np.where(sel)[0]; out = np.empty(g.shape[:2] + (len(idx),), "f4")
    for i0 in range(0, g.shape[0], 500):
        out[i0:i0 + 500] = np.asarray(g[i0:i0 + 500][:, :, idx], "f4")
    return out


def lm01(S, years, src, start=JUL1, length=365, last_excl=91, plus1=True):
    F = frame(S, start, length); pbar = E.moving(np.asarray(S, "f8").mean(1), years, src)
    C = np.cumsum(F - pbar[:, None], 1)
    bad = ~np.isfinite(F).all(1) | ~np.isfinite(pbar)
    Cc = np.where(np.isfinite(C), C, 0)
    on = np.argmin(Cc[:, :length - last_excl], 1) + (1 if plus1 else 0)
    wd = np.array([o + np.argmax(c[o:]) for o, c in zip(on, Cc)])
    return np.where(bad, np.nan, on + start), np.where(bad, np.nan, wd + start)


def frac_dates(F, lo, hi):
    cum = np.cumsum(F, 1); tot = cum[:, -1:]
    bad = ~np.isfinite(F).all(1) | ~(tot[:, 0] > 0)
    on = np.argmax(cum >= lo * tot, 1).astype("f8"); wd = np.argmax(cum >= hi * tot, 1).astype("f8")
    on[bad] = np.nan; wd[bad] = np.nan
    return on, wd


def accum_thr(F, thr):
    cum = np.cumsum(F, 1); hit = cum >= thr[None, None, :]
    k = np.argmax(hit, 1).astype("f8"); k[~hit.any(1)] = np.inf
    k[~np.isfinite(F).all(1)] = np.nan
    return k


def zw08_sh(clim, nharm=12, thr=5.0):
    pent = clim[..., :365, :].reshape(clim.shape[:-2] + (73, 5, clim.shape[-1])).mean(-2)
    c = np.fft.rfft(pent, axis=-2); c[..., nharm + 1:, :] = 0
    r = np.fft.irfft(c, n=73, axis=-2)
    rjul = r[..., 36:42, :].mean(-2)
    rf = np.roll(r, -36, axis=-2); rr = rf - rjul[..., None, :]
    wet = rr >= thr; has = wet.any(-2)
    on = wet.argmax(-2); peak = rf.argmax(-2)
    p = np.arange(73).reshape((1,) * (rf.ndim - 2) + (73, 1))
    after = (p > peak[..., None, :]) & ~wet
    wd = after.argmax(-2)
    ond = np.where(has, on * 5 + 2, np.nan); wdd = np.where(has & after.any(-2), wd * 5 + 2, np.nan)
    return ond, wdd


def wmed_nd(V, w):
    sh = V.shape; out = wmed(V.reshape(-1, sh[-1]), w); return out.reshape(sh[:-1])


def r3_window(G, years, y0, y1, wts, src, rng, nb=1000, yrs_list=None):
    sel = np.isin(years, yrs_list) if yrs_list is not None else (years >= y0) & (years <= y1)
    P = G[sel].astype("f8"); yy = years[sel]; ok = np.isfinite(P).all((1, 2)); P = P[ok]; yy = yy[ok]
    n = len(P)
    on, wd = zw08_sh(P.mean(0)); don, dwd = wmed(on[None], wts)[0], wmed(wd[None], wts)[0]
    flat = P.reshape(n, -1); cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=nb)
    ron, rwd = [], []
    for b0 in range(0, nb, 100):
        reps = (cnt[b0:b0 + 100] @ flat / n).reshape((-1,) + P.shape[1:])
        a, b = zw08_sh(reps); ron.append(wmed_nd(a, wts)); rwd.append(wmed_nd(b, wts))
    ron = np.concatenate(ron); rwd = np.concatenate(rwd)
    am = P @ (wts / wts.sum())
    ndjfm = np.concatenate([am[:, 304:], shift_next(am)[:, :90]], 1).mean(1)
    ndjfm = ndjfm[np.isfinite(ndjfm)]
    infl = n / neff(ndjfm) if len(ndjfm) > 3 else 1.0
    ve = np.mean(E.ve(yy, src))
    out = {"n": n, "n_eff": n / infl}
    for v, d, rep in (("on_dVE", don + JUL1, ron), ("wd_dVE", dwd + JUL1, rwd), ("len", dwd - don, rwd - ron)):
        out[v] = (d - ve if v != "len" else d, np.nanvar(rep, ddof=1) * infl)
    return out


def clim_test(A, B, var):
    from scipy import stats
    (da, qa), (db, qb) = A[var], B[var]
    se = np.sqrt(qa + qb); d = db - da
    dof = (qa + qb) ** 2 / (qa ** 2 / (A["n_eff"] - 1) + qb ** 2 / (B["n_eff"] - 1)) if se > 0 else np.nan
    p = float(2 * stats.t.sf(abs(d) / se, dof)) if se > 0 else (1.0 if d == 0 else 0.0)
    return d, se, p, da, db


def run_src(src, gp):
    years, g, c = E.load(REG, src)
    naus = c["regdef"]; w = c["w"]
    out = {}
    S = E.area_mean(g, naus, w)
    out["exist_regdef"] = lm01(S, years, src)
    Gn = read_cells(g, naus); wn = w[naus]
    Fs = frame(Gn, SEP1)
    on, wd = frac_dates(Fs[:, :SEASON], 0.15, 0.85)
    out["SWS08"] = (wmed(on, wn) + SEP1, wmed(wd, wn) + SEP1)
    on, wd = frac_dates(frame(S[:, :, None], SEP1)[:, :SEASON], 0.15, 0.85)
    out["SWS08_amean_sens"] = (on[:, 0] + SEP1, wd[:, 0] + SEP1)
    yh, gh, _ = E.load(REG, "holo"); i = np.where((yh >= 9701) & (yh <= 9800))[0]
    pmod = np.asarray(gh[i[0]:i[-1] + 1][:, :, naus], "f8").mean((0, 1))
    pobs = (gp["clim"][:, naus] * np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[:, None]).sum(0) / 365
    thr_eq = 50.0 * pmod / pobs
    for name, thr in (("LO07eq", thr_eq), ("LO07_50mm_sens", np.full(naus.sum(), 50.0))):
        k = accum_thr(Fs, thr); out[name] = (wmed(k, wn) + SEP1, np.full(len(years), np.nan))
    frames = [E.annual_frame(REG, src, d, years, on, wd) for d, (on, wd) in out.items()]
    U = pd.read_csv(E.ROOT / f"tab_coherence/regional_annual_{SRC_UNI[src]}.csv")
    U = U[(U.region == REG) & (U["mask"] == "primary")].set_index("year").reindex(years)
    for k, name, kind in (("R1", "exist_R1_sens", "yearly"), ("R2", "exist_R2", "yearly"),
                          ("R3", "exist_R3", "clim"), ("R4", "exist_R4", "yearly")):
        frames.append(E.annual_frame(REG, src, name, years, U[f"{k}on"].values + JUL1, U[f"{k}wd"].values + JUL1,
                                     kind=kind))
    info = dict(thr_eq=thr_eq, pmod=pmod, pobs=pobs)
    return pd.concat(frames, ignore_index=True), info


def r3_deltas():
    rng = np.random.default_rng(20261115)
    data = {}
    for src in E.SRCS:
        years, g, c = E.load(REG, src)
        sel = c["primary"] & c["b17ok"] & (c["lat"] >= -20)
        data[src] = (years, read_cells(g, sel), c["w"][sel])
    win = {}

    def do(wname):
        kind, a, b = E.WIN[wname]
        for src in (["holo"] if kind == "holo" else ["fut_ssp585", "fut_ssp245"]):
            yrs, G, wts = data[src]; win[(wname, src)] = r3_window(G, yrs, a, b, wts, src, rng)

    LATE = ("ka80",)
    for wname in [w for w in E.WIN if w not in LATE]:
        do(wname)
    yrs, G, wts = data["holo"]
    win[("h33late", "holo")] = r3_window(G, yrs, 0, 0, wts, "holo", rng, yrs_list=E.H33_LATE)
    win[("h33early", "holo")] = r3_window(G, yrs, 0, 0, wts, "holo", rng, yrs_list=E.H33_EARLY)
    for wname in LATE:
        do(wname)
    pers = dict(E.PERIODS); pers["holo33"] = ("h33late", "holo", "h33early", "holo")
    rows = []
    for per, (wa, sa, wb, sb) in pers.items():
        A, B = win[(wa, sa)], win[(wb, sb)]
        for v in ("on_dVE", "wd_dVE", "len"):
            d, se, p, da, db = clim_test(A, B, v)
            rows.append(dict(defn="exist_R3", kind="clim", period=per, var=v, delta=d, se=se, p=p,
                             neff_ref=A["n_eff"], neff_new=B["n_eff"], mean_ref=da, mean_new=db))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    clim_only = sys.argv[1:] == ["clim"]
    gp = np.load(HERE / "gpcc_AUS.npz")
    for src in ([] if clim_only else E.SRCS):
        df, info = run_src(src, gp)
        df.to_csv(HERE / f"P_annual_{src}.csv", index=False, float_format="%.3f")
        print(src, df.groupby("defn")[["on_dVE", "wd_dVE", "len"]].mean().round(1).to_string(), flush=True)
    if not clim_only:
        print("LO07 thresholds (mm): min %.1f median %.1f max %.1f; area-mean ratio model/obs %.3f" % (
            info["thr_eq"].min(), np.median(info["thr_eq"]), info["thr_eq"].max(),
            np.average(info["pmod"], weights=np.load(HERE.parent / "cells_AUS.npz")["w"][
                np.load(HERE.parent / "cells_AUS.npz")["regdef"]]) / info["pobs"].mean()))
    r3 = r3_deltas(); r3.to_csv(HERE / "P_clim_deltas.csv", index=False, float_format="%.4f")
    print(r3.round(2).to_string())
