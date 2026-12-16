#!/usr/bin/env python3
import numpy as np, pandas as pd
from scipy import stats
from saf_common import HERE, ROOT, REG, JUL1, cells, wmedian
import enslib, sigtest

rng = np.random.default_rng(20261115)
NB = 1000


def zw08_cells(clim):
    sh = clim.shape
    pent = clim.reshape(sh[:-2] + (73, 5, sh[-1])).mean(-2)
    f = np.fft.rfft(pent, axis=-2); f[..., 13:, :] = 0
    r = np.fft.irfft(f, n=73, axis=-2)
    rjul = r[..., 36:42, :].mean(-2, keepdims=True)
    rf = np.roll(r, -36, axis=-2)
    rr = rf - rjul
    wet = rr >= 5.0; has = wet.any(-2)
    on = wet.argmax(-2)
    peak = rf.argmax(-2)
    p = np.arange(73).reshape((1,) * (r.ndim - 2) + (73, 1))
    after = (p > np.expand_dims(peak, -2)) & ~wet
    wd = after.argmax(-2)
    return (np.where(has, on * 5 + 2, np.nan), np.where(has & after.any(-2), wd * 5 + 2, np.nan))


def region_dates(clim, w):
    on, wd = zw08_cells(clim)
    if on.ndim == 1:
        return wmedian(on, w) + JUL1, wmedian(wd, w) + JUL1
    return (np.array([wmedian(o, w) for o in on]) + JUL1, np.array([wmedian(x, w) for x in wd]) + JUL1)


def window(G, years, ysel, src, w):
    idx = np.where(ysel & np.isfinite(G).all((1, 2)))[0]
    P = np.asarray(G[idx], "f8"); n = len(idx); yrs = years[idx]
    on, wd = region_dates(P.mean(0), w)
    flat = P.reshape(n, -1)
    cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=NB)
    reps = (cnt @ flat / n).reshape((NB,) + P.shape[1:])
    ron, rwd = region_dates(reps, w)
    ww = w / w.sum(); am = P @ ww
    nxt = {y: k for k, y in enumerate(yrs)}
    nd = np.array([np.r_[am[k, 304:], am[nxt[y + 1], :90]].mean() if (y + 1) in nxt else am[k, 304:].mean()
                   for k, y in enumerate(yrs)])
    ne = sigtest.neff(nd); infl = n / ne
    ve = enslib.ve(yrs, src).mean()
    out = {"n_eff": ne, "n": n}
    for v, d, rep in (("on_dVE", on - ve, ron), ("wd_dVE", wd - ve, rwd), ("len", wd - on, rwd - ron)):
        out[v] = dict(val=d, var=np.nanvar(rep, ddof=1) * infl, frame=(on if v == "on_dVE" else wd) - JUL1)
    return out


def test(A, B, v):
    qa, qb = A[v]["var"], B[v]["var"]
    se = np.sqrt(qa + qb); d = B[v]["val"] - A[v]["val"]
    if not se > 0:
        return d, se, (1.0 if d == 0 else 0.0)
    dof = (qa + qb) ** 2 / (qa ** 2 / (A["n_eff"] - 1) + qb ** 2 / (B["n_eff"] - 1))
    return d, se, float(2 * stats.t.sf(abs(d) / se, dof))


def main():
    c = cells(); sel = c["ub17"]; w = c["w"][sel]
    G, Y = {}, {}
    for src in enslib.SRCS:
        Y[src], g, _ = enslib.load(REG, src)
        G[src] = np.asarray(g[:, :, sel], "f4")
    RF = np.load(ROOT / "data_unified/ref/ref_fields.npz")
    yh = Y["holo"]; k0 = (yh >= 9701) & (yh <= 9800)
    cl = np.asarray(G["holo"][k0], "f8").mean(0)
    on, wd = zw08_cells(cl)
    ron, rwd = RF["zwon_ka0"][c["iy"][sel], c["ix"][sel]], RF["zwwd_ka0"][c["iy"][sel], c["ix"][sel]]
    print("check ka0 cells: onset equal", int(np.sum(on == ron)), "/", len(on), " withdrawal equal",
          int(np.sum(wd == rwd)), "; max |diff|", np.nanmax(abs(on - ron)), np.nanmax(abs(wd - rwd)))
    win = {}

    def add(name):
        kind, a, b = enslib.WIN[name]
        for s in (["holo"] if kind == "holo" else ["fut_ssp585", "fut_ssp245"]):
            win[(name, s)] = window(G[s], Y[s], (Y[s] >= a) & (Y[s] <= b), s, w)

    first_run = [n for n in ("ka75", "ka0", "recent", "fut") if n in enslib.WIN]
    for name in first_run:
        add(name)
    win[("h33late", "holo")] = window(G["holo"], yh, np.isin(yh, enslib.H33_LATE), "holo", w)
    win[("h33early", "holo")] = window(G["holo"], yh, np.isin(yh, enslib.H33_EARLY), "holo", w)
    for name in enslib.WIN:
        if name not in first_run:
            add(name)
    pers = dict(enslib.PERIODS); pers["holo33"] = ("h33late", "holo", "h33early", "holo")
    rows = []
    for per, (wa, sa, wb, sb) in pers.items():
        A, B = win[(wa, sa)], win[(wb, sb)]
        for v in ("on_dVE", "wd_dVE", "len"):
            d, se, p = test(A, B, v)
            rows.append(dict(defn="exist_R3", kind="clim", period=per, var=v, delta=d, se=se, p=p,
                             neff_ref=A["n_eff"], neff_new=B["n_eff"], mean_ref=A[v]["val"], mean_new=B[v]["val"],
                             dframe=(B[v]["frame"] - A[v]["frame"]) if v != "len" else d))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "r3clim_deltas.csv", index=False, float_format="%.4f")
    print(df.round(3).to_string())
    td = pd.read_csv(ROOT / "tab_coherence/deltas.csv")
    td = td[(td.region == "SAF") & (td["mask"] == "primary")].set_index("period")
    for per, tp in (("holo75", "holocene"), ("fut585", "ssp585"), ("fut245", "ssp245"), ("hist", "hist")):
        m = df[(df.period == per)].set_index("var")
        print(f"check {per}: mine on {m.loc['on_dVE', 'dframe']:+.1f} wd {m.loc['wd_dVE', 'dframe']:+.1f} | "
              f"tab_coherence R3on {td.loc[tp, 'R3on']:+.1f} R3wd {td.loc[tp, 'R3wd']:+.1f}")


if __name__ == "__main__":
    main()
