#!/usr/bin/env python3
import json, sys
import numpy as np, pandas as pd
import nam_common as N
E = N.E
DOMS = ("core", "sa14", "gf21", "nwmex", "swmex", "aznm")
CLIM = {"g13_eq": ("gf21", "T_quantile"), "g13_orig_sens": ("gf21", "T_orig")}


def series(src):
    f = N.HERE / f"series_{src}.npz"
    if f.exists():
        z = np.load(f); return z["years"], {k: z[k] for k in DOMS}
    yrs, g, _ = E.load(N.REG, src)
    Wm = np.stack([(N.W * N.DOM[k]) / (N.W * N.DOM[k]).sum() for k in DOMS], 1)
    out = np.empty((len(yrs), 365, len(DOMS)))
    for i0 in range(0, len(yrs), 400):
        out[i0:i0 + 400] = np.asarray(g[i0:i0 + 400], "f8") @ Wm
    S = {k: out[:, :, j] for j, k in enumerate(DOMS)}
    np.savez(f, years=yrs, **S)
    return yrs, S


def three_year(a):
    nan = np.full((1, a.shape[1]), np.nan)
    return np.hstack([np.vstack([nan, a[:-1]]), a, np.vstack([a[1:], nan])])


def lm01(S, pbar, last_ok=273):
    C = np.cumsum(S - pbar[:, None], 1)
    on = np.argmin(C[:, :last_ok], 1) + 1.0
    wd = np.array([o + np.argmax(c[int(o):]) for o, c in zip(on, C)], float)
    bad = ~np.isfinite(S).all(1) | ~np.isfinite(pbar)
    return np.where(bad, np.nan, on), np.where(bad, np.nan, wd)


def sa14(S):
    P5 = N.pentads(S); F = np.cumsum(P5, 1) / P5.sum(1, keepdims=True)
    on = (F >= 0.2).argmax(1) * 5 + 2.0; wd = (F >= 0.8).argmax(1) * 5 + 2.0
    bad = ~np.isfinite(S).all(1)
    return np.where(bad, np.nan, on), np.where(bad, np.nan, wd)


def grantz(S, ve_y, d0, d1, lo=0.10, hi=0.90):
    on, wd = np.full(len(S), np.nan), np.full(len(S), np.nan)
    for i, s in enumerate(S):
        if not np.isfinite(s).all():
            continue
        a, b = N.ve_anchor(d0, ve_y[i]), N.ve_anchor(d1, ve_y[i])
        c = np.cumsum(s[a:b + 1]); t = c[-1]
        on[i] = a + np.argmax(c >= lo * t); wd[i] = a + np.argmax(c >= hi * t)
    return on, wd


def a12(S, pbar):
    P3 = N.pentads(three_year(S).reshape(len(S), 3, 365)).reshape(len(S), 219)
    on, wd = np.full(len(S), np.nan), np.full(len(S), np.nan)
    a12.nrelax = [0, 0]

    def find(c_pre, c_post, start, need):
        for p in range(start, 146):
            if c_pre[p] >= need and c_post[p] >= need:
                return p
        return None
    for i in range(len(S)):
        x = P3[i]
        if not np.isfinite(x[65:146 + 8]).all() or not np.isfinite(pbar[i]):
            continue
        up = (x > pbar[i]).astype(int); dn = 1 - up
        k = np.arange(219)
        pre_dn = np.array([dn[max(p - 8, 0):p].sum() for p in k]); post_up = np.array([up[p + 1:p + 9].sum() for p in k])
        pre_up = np.array([up[max(p - 8, 0):p].sum() for p in k]); post_dn = np.array([dn[p + 1:p + 9].sum() for p in k])
        o = find(pre_dn, post_up, 73, 6)
        if o is None:
            o = find(pre_dn, post_up, 73, 5); a12.nrelax[0] += o is not None
        if o is None:
            continue
        r = find(pre_up, post_dn, o + 1, 6)
        if r is None:
            r = find(pre_up, post_dn, o + 1, 5); a12.nrelax[1] += r is not None
        on[i] = (o - 73) * 5 + 2.0
        wd[i] = (r - 73) * 5 + 2.0 if r is not None else np.nan
    return on, wd


DIL = np.arange(28, 55, 2)


def gf21(S):
    P3 = N.pentads(three_year(S).reshape(len(S), 3, 365)).reshape(len(S), 219)
    cs = np.concatenate([np.zeros((len(S), 1)), np.cumsum(P3, 1)], 1)
    b = np.arange(73, 146)
    tot = np.zeros((len(S), 73))
    for a in DIL:
        h = a // 2
        tot += ((cs[:, b + h] - cs[:, b]) - (cs[:, b] - cs[:, b - h])) / a
    ok = np.isfinite(tot).all(1)
    tot = np.where(ok[:, None], tot, 0)
    ion = tot.argmax(1)
    after = np.arange(73)[None, :] > ion[:, None]
    iwd = np.where(after, tot, np.inf).argmin(1)
    n_before = int(((tot.argmin(1) < ion) & ok).sum())
    on = ion * 5 + 2.0; wd = np.where(after.any(1), iwd * 5 + 2.0, np.nan)
    return np.where(ok, on, np.nan), np.where(ok, wd, np.nan), n_before


def g13_daily(S, ve_y, T, d0=90, n_on=3, n_wd=7):
    on, wd = np.full(len(S), np.nan), np.full(len(S), np.nan)
    for i, x in enumerate(S):
        if not np.isfinite(x).all():
            continue
        o = N.first_run(x > T, n_on, start=N.ve_anchor(d0, ve_y[i]))
        if np.isfinite(o):
            on[i] = o; wd[i] = N.first_run(x < T, n_wd, start=int(o) + 1)
    return on, wd


def g13(S, ve_y, T, d0=90):
    P5 = N.pentads(S); on, wd = np.full(len(S), np.nan), np.full(len(S), np.nan)
    for i, x in enumerate(P5):
        if not np.isfinite(x).all():
            continue
        p0 = int(np.round(N.ve_anchor(d0, ve_y[i]) / 5))
        o = N.first_run(x > T, 1, start=p0)
        if not np.isfinite(o):
            continue
        r = N.first_run(x < T, 2, start=int(o) + 1)
        on[i] = o * 5 + 2.0; wd[i] = r * 5 + 2.0 if np.isfinite(r) else np.nan
    return on, wd


def higgins(S, ve_y, T, n=5, d0=120):
    on = np.full(len(S), np.nan)
    T = np.broadcast_to(T, (len(S),))
    for i, x in enumerate(S):
        if not np.isfinite(x).all() or not np.isfinite(T[i]):
            continue
        on[i] = N.first_run(x >= T[i], n, start=N.ve_anchor(d0, ve_y[i]))
    return on, np.full(len(S), np.nan)


def clim_windows(src, S, yrs, vey, th, nb=1000, seed=20261115):
    rng = np.random.default_rng(seed)
    if src == "holo":
        wins = {w: E.WIN[w][1:] for w in ("ka75", "ka0")}
        wins.update(h33early=E.H33_EARLY, h33late=E.H33_LATE)
        wins.update({w: v[1:] for w, v in E.WIN.items() if v[0] == "holo" and w not in wins})
    else:
        wins = {w: v[1:] for w, v in E.WIN.items() if v[0] == "fut"}
    out = {}
    for w, spec in wins.items():
        sel = np.isin(yrs, spec) if isinstance(spec, np.ndarray) else (yrs >= spec[0]) & (yrs <= spec[1])
        for k, (dom, tk) in CLIM.items():
            X = S[dom][sel]; ok = np.isfinite(X).all(1); X = X[ok]; n = len(X); vy = vey[sel][ok]
            infl = n / E.sigtest.neff(X[:, 120:273].mean(1))
            on = g13_daily(X.mean(0)[None], [vy.mean()], th[dom][tk])[0][0]
            cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=nb)
            ron = g13_daily(cnt @ X / n, np.full(nb, vy.mean()), th[dom][tk])[0]
            out.setdefault(k, {})[w] = dict(n=n, n_eff=n / infl, on_dVE=on - vy.mean(),
                                            on_var=float(np.nanvar(ron, ddof=1) * infl),
                                            frac_nan=float(np.isnan(ron).mean()))
    json.dump(out, open(N.HERE / f"clim_windows_{src}.json", "w"), indent=1)


def run(src):
    yrs, S = series(src)
    vey = E.ve(yrs, src)
    th = json.load(open(N.HERE / "thresholds.json"))
    pbar = {k: E.moving(S[k].mean(1), yrs, src) for k in ("core", "swmex")}
    ka0 = json.load(open(N.HERE / "thresholds.json"))["swmex"]["Pbar_mod"]
    D = {}
    D["lm01_core"] = lm01(S["core"], pbar["core"])
    D["sa14_core"] = sa14(S["core"])
    D["sa14_box_sens"] = sa14(S["sa14"])
    D["grantz07_core"] = grantz(S["core"], vey, 120, 303)
    D["grantz07_JAS_sens"] = grantz(S["core"], vey, 181, 272)
    D["a12_core"] = a12(S["core"], pbar["core"]); print("a12: years with relaxed onset / retreat", a12.nrelax)
    *D["gf21"], nb = gf21(S["gf21"]); print("gf21: years with global minimum before onset", nb)
    *D["gf21_core_sens"], nb = gf21(S["core"]); print("gf21_core_sens: years with global minimum before onset", nb)
    clim = E.moving(S["gf21"], yrs, src)
    for k, (dom, tk) in CLIM.items():
        D[k] = (g13_daily(clim, vey, th[dom][tk])[0], np.full(len(yrs), np.nan))
    clim_windows(src, S, yrs, vey, th)
    D["g13_gf21yr_sens"] = g13(S["gf21"], vey, th["gf21"]["T_quantile"])
    D["higgins99_sw_eq"] = higgins(S["swmex"], vey, th["swmex"]["T_quantile"])
    D["higgins99_sw_orig_sens"] = higgins(S["swmex"], vey, th["swmex"]["T_orig"])
    D["higgins99_nw_eq_sens"] = higgins(S["nwmex"], vey, th["nwmex"]["T_quantile"])
    D["higgins99_nw_orig_sens"] = higgins(S["nwmex"], vey, th["nwmex"]["T_orig"])
    D["higgins99_sw_mov_sens"] = higgins(S["swmex"], vey, th["swmex"]["T_quantile"] * pbar["swmex"] / ka0)
    df = pd.concat([E.annual_frame(N.REG, src, k, yrs, on, wd, kind="clim" if k in CLIM else "yearly")
                    for k, (on, wd) in D.items()], ignore_index=True)
    df.to_csv(N.HERE / f"p_annual_{src}.csv", index=False, float_format="%.3f")
    g = df.groupby("defn")[["on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]]
    print(src, "\n", pd.concat([g.mean().round(1), g.count()["on_cal"].rename("n_on"),
                                g.count()["wd_cal"].rename("n_wd")], axis=1).to_string())


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
