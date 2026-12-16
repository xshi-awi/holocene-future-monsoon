#!/usr/bin/env python3
import json
import numpy as np, pandas as pd
from sascommon import (E, ROOT, HERE, CELLS, INDIA, KERALA, W, wmedian, ve_day, load_cells, moving_chunked,
                       neighbours, clim_delta, period_pairs, sel_years)

REV_L, REV_LEAD = 10, 15
KER_OBS_JJAS = 16.7
INDIA_OBS_JJAS = 7.2
JJAS = slice(151, 273); MJJAS = slice(120, 273)

NB = neighbours(INDIA)
R3SEL = CELLS["primary"] & CELLS["b17ok"] & (CELLS["lat"] >= 5) & (CELLS["lat"] < 30) & (CELLS["lon"] >= 60)
NEED = INDIA | KERALA | R3SEL
NEED[NB[NB >= 0]] = True
IDX = np.where(NEED)[0]; POS = {k: i for i, k in enumerate(IDX)}
iI = np.array([POS[k] for k in np.where(INDIA)[0]])
iK = np.array([POS[k] for k in np.where(KERALA)[0]])
iR3 = np.array([POS[k] for k in np.where(R3SEL)[0]])
NBp = np.array([[POS[k] if k >= 0 else -1 for k in row] for row in NB])
wI, wK, wR3 = W[INDIA], W[KERALA], W[R3SEL]


def cumanom(F, pbar, last_ok=273):
    C = np.cumsum(F - pbar[:, None], 1)
    bad = ~np.isfinite(F).all(1) | ~np.isfinite(pbar)
    C = np.where(bad[:, None], 0, C)
    on = np.argmin(C[:, :last_ok], 1) + 1
    wd = np.array([o + np.argmax(c[o:]) for o, c in zip(on, C)])
    return np.where(bad, np.nan, on), np.where(bad, np.nan, wd)


def pent(P):
    return P.reshape(P.shape[:-2] + (73, 5, P.shape[-1])).mean(-2)


def harm12(Pp):
    f = np.fft.rfft(Pp, axis=-2); f[..., 13:, :] = 0
    return np.fft.irfft(f, 73, axis=-2)


def wl02_cells(Pp, thr=5.0):
    r = harm12(Pp); rr = r - r[..., 0:6, :].mean(-2, keepdims=True)
    wet = rr >= thr; has = wet.any(-2)
    on = np.where(has, wet.argmax(-2) * 5 + 2, np.nan)
    peak = r.argmax(-2)
    p = np.arange(73).reshape((1,) * (r.ndim - 2) + (73, 1))
    after = (p > np.expand_dims(peak, -2)) & ~wet
    wd = np.where(has & after.any(-2), after.argmax(-2) * 5 + 2, np.nan)
    return on, wd


def ku06_cells(Pp_need, thr=0.618):
    nb = np.where(NBp >= 0, NBp, NBp.max())
    sm = Pp_need[..., nb]
    sm = np.where(NBp >= 0, sm, np.nan)
    sm = np.nanmean(sm, -1)
    r = harm12(sm)
    pmax, pmin = r.max(-2, keepdims=True), r.min(-2, keepdims=True)
    npi = (r - pmin) / (pmax - pmin)
    peak = r.argmax(-2); okc = (peak >= 12) & (peak <= 54)
    above = npi > thr
    has = above.any(-2) & okc
    on_p = above.argmax(-2)
    p = np.arange(73).reshape((1,) * (r.ndim - 2) + (73, 1))
    after = (p > np.expand_dims(on_p, -2)) & ~above
    on = np.where(has, on_p * 5 + 2, np.nan)
    wd = np.where(has & after.any(-2), after.argmax(-2) * 5 + 2, np.nan)
    return on, wd


def reg_wl02(Pp_need, thr=5.0):
    on, wd = wl02_cells(Pp_need[..., iI], thr); return wmedian(on, wI), wmedian(wd, wI)


def reg_ku06(Pp_need):
    on, wd = ku06_cells(Pp_need); return wmedian(on, wI), wmedian(wd, wI)


def reg_r3(Pp_need):
    on, wd = wl02_cells(Pp_need[..., iR3], 5.0); return wmedian(on, wR3), wmedian(wd, wR3)


def m18(P, S, onA, wdA, years, src):
    Sc = E.moving(S, years, src)
    Oc, Dc = cumanom(Sc, Sc.mean(1))
    Pc = moving_chunked(P, years, src)
    cx = Pc.mean(1)
    Cc = np.cumsum(Pc - cx[:, None, :], 1)
    oc = np.argmin(Cc[:, :273, :], 1) + 1
    day = np.arange(365)[None, :, None]
    dc = np.argmax(np.where(day >= oc[:, None, :], Cc, -np.inf), 1)
    del Cc, Pc
    t_on = onA[:, None] + (oc - Oc[:, None])
    t_wd = wdA[:, None] + (dc - Dc[:, None])
    lon_ = np.full(t_on.shape, np.nan); lwd = np.full(t_on.shape, np.nan)
    for i0 in range(0, P.shape[0], 500):
        s = slice(i0, i0 + 500)
        A = P[s] - cx[s][:, None, :]
        up = np.zeros(A.shape, bool); up[:, 1:] = (A[:, 1:] >= 0) & (A[:, :-1] < 0)
        dn = np.zeros(A.shape, bool); dn[:, :-1] = (A[:, :-1] >= 0) & (A[:, 1:] < 0)
        d_on = np.where(up, np.abs(day - t_on[s][:, None, :]), np.inf)
        o = np.argmin(d_on, 1).astype("f8"); o[~np.isfinite(d_on.min(1))] = np.nan
        d_wd = np.where(dn & (day > o[:, None, :]), np.abs(day - t_wd[s][:, None, :]), np.inf)
        w_ = np.argmin(d_wd, 1).astype("f8"); w_[~np.isfinite(d_wd.min(1))] = np.nan
        lon_[s], lwd[s] = o, w_
    bad = ~np.isfinite(t_on) | ~np.isfinite(P).all(1)
    lon_[bad] = np.nan; lwd[bad] = np.nan
    return wmedian(lon_, wI), wmedian(lwd, wI)


def sa14(P):
    tot = P.sum(1)
    F = np.cumsum(P, 1) / tot[:, None, :]
    on = np.argmax(F >= 0.2, 1).astype("f8"); wd = np.argmax(F >= 0.8, 1).astype("f8")
    bad = ~np.isfinite(tot) | (tot <= 0)
    on[bad] = np.nan; wd[bad] = np.nan
    return wmedian(on, wI), wmedian(wd, wI)


def as88(SK, T, years, src, L=REV_L, lead=REV_LEAD):
    T = np.broadcast_to(np.asarray(T, "f8"), (len(years),))
    st = ve_day(years, src, 120)
    cs = np.concatenate([np.zeros((len(years), 1)), np.cumsum(SK, 1)], 1)
    m5 = np.full(SK.shape, np.nan); m5[:, :361] = (cs[:, 5:366] - cs[:, :361]) / 5
    on = np.full(len(years), np.nan); nrev = np.zeros(len(years), int)
    day = np.arange(365)
    for i in range(len(years)):
        if not np.isfinite(SK[i]).all():
            continue
        cand = (SK[i] >= T[i]) & (m5[i] >= T[i]) & (day >= st[i]) & (day <= 300)
        light = SK[i] < T[i]
        d = np.argmax(cand) if cand.any() else -1
        while d >= 0:
            run, rev = 0, -1
            for k in range(d + 1, min(d + lead + L, 365)):
                run = run + 1 if light[k] else 0
                if run >= L and k - L + 1 <= d + lead:
                    later = np.where(cand & (day > k))[0]
                    rev = later[0] if len(later) else -1
                    break
            if rev < 0:
                break
            d = rev; nrev[i] += 1
        if d >= 0:
            on[i] = d
    as88.nrev = nrev
    return on


def mr14(P, years, src, wet=1.0, dry=5.0):
    st, en = ve_day(years, src, 90), ve_day(years, src, 303)
    day = np.arange(365)
    msk = (day[None, :] >= st[:, None]) & (day[None, :] <= en[:, None])
    ssum = np.zeros(P.shape[0::2]); scnt = np.zeros(P.shape[0::2])
    for i0 in range(0, P.shape[0], 500):
        s = slice(i0, i0 + 500); Q = P[s].astype("f8"); n = Q.shape[0]
        cs = np.concatenate([np.zeros((n, 1, Q.shape[2])), np.cumsum(Q, 1)], 1)
        s5 = np.full(Q.shape, np.nan); s5[:, :361] = cs[:, 5:366] - cs[:, :361]
        use = (Q >= wet) & msk[s][:, :, None] & np.isfinite(s5)
        ssum[s] = np.where(use, s5, 0).sum(1); scnt[s] = use.sum(1)
        bad = ~np.isfinite(Q).all(1); ssum[s][bad] = np.nan; scnt[s][bad] = np.nan
    thr = E.moving(ssum, years, src) / E.moving(scnt, years, src)
    on = np.full(thr.shape, np.nan)
    for i0 in range(0, P.shape[0], 500):
        s = slice(i0, i0 + 500); Q = P[s]; n = Q.shape[0]
        cs = np.concatenate([np.zeros((n, 1, Q.shape[2]), "f4"), np.cumsum(Q, 1)], 1)
        s5 = np.full(Q.shape, np.nan, "f4"); s5[:, :361] = cs[:, 5:366] - cs[:, :361]
        s10 = np.full(Q.shape, np.nan, "f4"); s10[:, :356] = cs[:, 10:366] - cs[:, :356]
        dry10 = (s10 < dry).astype("i4")
        cd = np.concatenate([np.zeros((n, 1, Q.shape[2]), "i4"), np.cumsum(dry10, 1)], 1)
        anydry = np.ones(Q.shape, bool)
        anydry[:, :344] = (cd[:, 22:366] - cd[:, 1:345]) > 0
        cond = (Q >= wet) & (s5 >= thr[s][:, None, :]) & ~anydry & msk[s][:, :, None]
        o = np.where(cond.any(1), cond.argmax(1), np.nan)
        o[~np.isfinite(Q).all(1)] = np.nan
        on[s] = o
    return wmedian(on, wI)


def run(src, T_eq=None):
    years, P = load_cells(src, NEED)
    PI = P[..., iI]
    S = (PI.astype("f8") @ wI) / wI.sum()
    SK = (P[..., iK].astype("f8") @ wK) / wK.sum()
    out, info = {}, {}
    on, wd = cumanom(S, E.moving(S.mean(1), years, src))
    ex = pd.read_csv(ROOT / f"data_regdef/regdef_annual_{src}.csv"); ex = ex[ex.region == "SAS"].set_index("year")
    exo = ex.on_cal.reindex(years).values; exw = ex.wd_cal.reindex(years).values
    m = np.isfinite(exo) & np.isfinite(on)
    info["nm16_check"] = dict(n=int(m.sum()), on_diff=int((exo[m] != on[m]).sum()), wd_diff=int((exw[m] != wd[m]).sum()))
    out["exist_regdef"] = ("yearly", exo, exw)
    out["M18_sens"] = ("yearly",) + m18(PI, S, on, wd, years, src)
    out["SA14"] = ("yearly",) + sa14(PI)
    Pp = pent(P)
    Ppm = E.moving(Pp, years, src)
    out["WL02"] = ("clim",) + reg_wl02(Ppm)
    out["KU06"] = ("clim",) + reg_ku06(Ppm)
    if src == "holo":
        k0 = sel_years(years, src, "ka0")
        T_eq = 10.0 * np.nanmean(SK[k0][:, JJAS]) / KER_OBS_JJAS
        info["kerala_jjas_ka0"] = float(np.nanmean(SK[k0][:, JJAS]))
        info["india_jjas_ka0"] = float(np.nanmean(S[k0][:, JJAS]))
        info["india_ratio_to_obs"] = info["india_jjas_ka0"] / INDIA_OBS_JJAS
        info["AS88_T_eq"] = T_eq
    nan = np.full(len(years), np.nan)
    out["AS88"] = ("yearly", as88(SK, T_eq, years, src), nan)
    info["AS88_revival_years"] = int((as88.nrev > 0).sum()); info["AS88_n_years"] = int(np.isfinite(out["AS88"][1]).sum())
    out["AS88_abs_sens"] = ("yearly", as88(SK, 10.0, years, src), nan)
    Tm = 10.0 * E.moving(SK, years, src)[:, JJAS].mean(1) / KER_OBS_JJAS
    out["AS88_rel_sens"] = ("yearly", as88(SK, Tm, years, src), nan)
    out["MR14"] = ("yearly", mr14(PI, years, src), nan)
    tag = {"holo": "holo", "fut_ssp585": "ssp585", "fut_ssp245": "ssp245"}[src]
    R = pd.read_csv(ROOT / f"tab_coherence/regional_annual_{tag}.csv")
    R = R[(R["mask"] == "primary") & (R.region == "SAS")].set_index("year").reindex(years)
    for k, nm, kd in (("R1", "exist_R1_sens", "yearly"), ("R2", "exist_R2_sens", "yearly"),
                      ("R3", "exist_R3_sens", "clim"), ("R4", "exist_R4_sens", "yearly")):
        out[nm] = (kd, R[f"{k}on"].values.astype("f8"), R[f"{k}wd"].values.astype("f8"))
    frames = [E.annual_frame("SAS", src, d, years, o, w_, kind=k) for d, (k, o, w_) in out.items()]
    df = pd.concat(frames, ignore_index=True)
    mj = (P[..., iI][:, MJJAS].astype("f8").mean(1) @ wI) / wI.sum()
    mjr3 = (P[..., iR3][:, MJJAS].astype("f8").mean(1) @ wR3) / wR3.sum()
    return years, df, Pp, mj, mjr3, T_eq, info


def clim_windows(store, rng):
    import sys
    from scipy import stats
    sys.path.insert(0, str(ROOT / "data_unified"))
    from unified import region_box, W2D
    rf = np.load(ROOT / "data_unified/ref/ref_fields.npz"); mk = np.load(ROOT / "data_unified/ref/masks.npz")
    rf = {k: rf[k] for k in rf.files if k.startswith("zw")}
    rf.update(np.load(HERE / "r3_ref_fields.npz"))
    r3full = region_box("SAS") & mk["primary"] & mk["b17ok"]
    holo_w = [w for w, (s_, _, _) in E.WIN.items() if s_ == "holo"]

    def kk(w, s):
        return w if w in holo_w + ["recent"] else ("fut585" if s == "fut_ssp585" else "fut245")

    def r3exact(w, s):
        return (wmedian(rf[f"zwon_{kk(w, s)}"][r3full], W2D[r3full]),
                wmedian(rf[f"zwwd_{kk(w, s)}"][r3full], W2D[r3full]))
    rows = []
    funs = {"WL02": (reg_wl02, False), "KU06": (reg_ku06, False), "exist_R3_sens": (reg_r3, True)}
    pairs = {pp[0]: pp for pp in period_pairs()}
    order = ["holo75"] + [k for k in pairs if k not in ("holo", "holo75")] + ["holo"]
    for per, wa, sa, wb, sb in (pairs[k] for k in order):
        ya, Pa, mja, mjra = store[sa]; yb, Pb, mjb, mjrb = store[sb]
        ka, kb = sel_years(ya, sa, wa), sel_years(yb, sb, wb)
        for d, (fun, isr3) in funs.items():
            r = clim_delta(fun, Pa[ka], Pb[kb], ya[ka], yb[kb], sa, sb, (mjra if isr3 else mja)[ka],
                           (mjrb if isr3 else mjb)[kb], rng)
            exact = {}
            if isr3 and per != "holo33":
                A_, B_ = r3exact(wa, sa), r3exact(wb, sb)
                vea = float(np.mean(E.ve(ya[ka], sa))); veb = float(np.mean(E.ve(yb[kb], sb)))
                exact = {"on": ((B_[0] - veb) - (A_[0] - vea), A_[0] - vea, B_[0] - veb),
                         "wd": ((B_[1] - veb) - (A_[1] - vea), A_[1] - vea, B_[1] - veb),
                         "len": ((B_[1] - B_[0]) - (A_[1] - A_[0]), A_[1] - A_[0], B_[1] - B_[0])}
            for v, (dl, se, p, ma, mb, na, nb_, dof) in r.items():
                if v in exact:
                    dd, ma, mb = exact[v]
                    p = float(2 * stats.t.sf(abs(dd) / se, dof)) if se > 0 else (1.0 if dd == 0 else 0.0)
                else:
                    dd = dl
                rows.append(dict(defn=d, kind="clim", period=per, var={"on": "on_dVE", "wd": "wd_dVE", "len": "len"}[v],
                                 delta=dd, se=se, p=p, neff_ref=na, neff_new=nb_, mean_ref=ma, mean_new=mb,
                                 delta_subdomain=dl))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import time
    t0 = time.time(); store = {}; info_all = {}; T_eq = None
    for src in ("holo", "fut_ssp585", "fut_ssp245"):
        years, df, Pp, mj, mjr3, T_eq, info = run(src, T_eq)
        df.to_csv(HERE / f"p_annual_{src}.csv", index=False, float_format="%.3f")
        store[src] = (years, Pp, mj, mjr3); info_all[src] = info
        print(src, "done", round(time.time() - t0), "s", info, flush=True)
        print(df.groupby("defn")[["on_dVE", "wd_dVE", "len"]].mean().round(1).to_string(), flush=True)
    rng = np.random.default_rng(20261115)
    cd = clim_windows(store, rng)
    cd.to_csv(HERE / "p_clim_deltas.csv", index=False, float_format="%.4g")
    json.dump(info_all, open(HERE / "p_check.json", "w"), indent=1, default=float)
    print(cd[cd.period.isin(["holo", "fut585"])].round(2).to_string(), flush=True)
    print("total", round(time.time() - t0), "s")
