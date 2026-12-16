#!/usr/bin/env python3
import sys
import numpy as np, pandas as pd
from samlib import (HERE, REG, enslib, domains, smooth31, qm_threshold, two_years, pentads_jul, pent_date, MON0,
                    OBS_FRAC, gan_rule, marengo_rule, nfr_rule, lm07_kernel, b17_kernel, wmedian_rows,
                    moving_quantile_mask, cell_stats, load_cells, area_mean_cols)

ROOT = HERE.parent.parent


def cumanom_jul(S, years, src):
    F = enslib.frame_jul(S); pbar = enslib.moving(S.mean(1), years, src)
    C = np.cumsum(F - pbar[:, None], 1)
    bad = ~np.isfinite(F).all(1) | ~np.isfinite(pbar)
    Cz = np.where(np.isfinite(C), C, 0)
    on = np.argmin(Cz[:, :274], 1) + 1
    wd = np.array([o + np.argmax(c[o:]) for o, c in zip(on, Cz)])
    return np.where(bad, np.nan, on + 181.0), np.where(bad, np.nan, wd + 181.0)


def ref0ka():
    f = HERE / "ref0ka.npz"
    if f.exists():
        return dict(np.load(f))
    years, g, c = enslib.load(REG, "holo"); d = domains(c)
    sel = np.where((years >= 9701) & (years <= 9800))[0]
    gan = np.nanmean(enslib.area_mean(g[sel], d["gan"], c["w"]), 0)
    sams = np.nanmean(enslib.area_mean(g[sel], d["sams"], c["w"]), 0)
    sm = smooth31(gan)
    out = dict(gan_clim=gan, sams_clim=sams, gan_sm=sm, sams_mean=np.array(sams.mean()),
               thr_qm=np.array([qm_threshold(sm, OBS_FRAC[t]) for t in (3.5, 4.0, 4.5)]))
    np.savez(f, **out)
    return out


def grid_defs(G, pos, years, src, w, label):
    pos = np.asarray(pos, np.int64)
    am, mm, c1 = cell_stats(G, pos)
    pbar = enslib.moving(am, years, src)
    mclim = enslib.moving(mm, years, src)
    dry = np.where(np.isfinite(mclim).all(1), np.argmin(np.where(np.isfinite(mclim), mclim, np.inf), 1), 0)
    s0 = (MON0[dry] - 10).astype(np.int64)
    c1m = enslib.moving(c1.real, years, src) + 1j * enslib.moving(c1.imag, years, src)
    dmax = (-np.angle(c1m) * 365.0 / (2 * np.pi)) % 365.0
    ok = np.isfinite(pbar) & np.isfinite(dmax)
    dmax = np.where(ok, dmax, 0.0)
    t_on = np.rint(dmax + 182.5).astype(np.int64) % 365
    dm = np.rint(dmax).astype(np.int64) % 365
    t_wd = np.where(dm < t_on, dm + 365, dm)
    pbar = np.ascontiguousarray(np.where(ok, pbar, np.nan))
    on7, wd7 = lm07_kernel(G, pos, s0, pbar)
    onb = b17_kernel(G, pos, t_on, pbar, 1.0, 300)
    wdb = b17_kernel(G, pos, t_wd, pbar, -1.0, 300)
    wdb = np.where(wdb > onb, wdb, np.nan)
    onb = moving_quantile_mask(onb, years, src); wdb = moving_quantile_mask(wdb, years, src)
    ww = np.asarray(w, "f8")
    print(f"  {label}: {len(pos)} cells; LM07 mean start day {np.nanmean(s0):.1f}, B17 mean onset t0 "
          f"{np.nanmean(t_on):.1f}, demise t0 {np.nanmean(t_wd):.1f}", flush=True)
    return {"LM07": (wmedian_rows(on7, ww), wmedian_rows(wd7, ww)),
            "B17": (wmedian_rows(onb, ww), wmedian_rows(wdb, ww))}


def run(src):
    years, g, c = enslib.load(REG, src); d = domains(c); w = c["w"]
    R = ref0ka()
    out = {}
    union = d["gan"] | d["sector_b17"] | d["sams"]
    cols = np.where(union)[0]
    G = load_cells(g, cols)
    pos = {k: np.searchsorted(cols, np.where(d[k])[0]) for k in ("gan", "sector_b17", "sams")}
    wts = {k: w[d[k]] for k in pos}
    print(src, "cells loaded", G.shape, flush=True)

    def amean(mask):
        return area_mean_cols(G, np.searchsorted(cols, np.where(mask)[0]), w[mask])
    S = amean(d["gan"])
    on, wd = cumanom_jul(S, years, src)
    out["exist_regdef_recalc"] = (on, wd)
    S2 = two_years(S); P5 = pentads_jul(S2)
    ny = len(years)
    q35, q40, q45 = R["thr_qm"]
    mov_sm = smooth31(enslib.moving(S, years, src))
    mq = {t: np.array([qm_threshold(r, OBS_FRAC[t]) if np.isfinite(r).all() else np.nan for r in mov_sm])
          for t in (3.5, 4.0, 4.5)}
    U0 = np.zeros_like(P5)
    for nm, thr in (("GAN04P", np.full(ny, q40)), ("GAN04P_abs_sens", np.full(ny, 4.0)), ("GAN04P_mov_sens", mq[4.0])):
        k_on, k_wd = gan_rule(P5, U0, thr, 6, 60, 65, False, True)
        out[nm] = (np.where(k_on > -999, pent_date(k_on), np.nan), np.where(k_wd > -999, pent_date(k_wd), np.nan))
    for nm, (a, b, cth) in (("MAR01", (q35, q40, q45)), ("MAR01_abs_sens", (3.5, 4.0, 4.5)),
                            ("MAR01_mov_sens", (mq[3.5], mq[4.0], mq[4.5]))):
        t0 = np.broadcast_to(b, (ny,)).astype("f8"); tlo = np.broadcast_to(a, (ny,)).astype("f8")
        thi = np.broadcast_to(cth, (ny,)).astype("f8")
        k_on, k_wd = marengo_rule(P5, t0, tlo, thi, 0, 60, 65)
        out[nm] = (np.where(k_on > -999, pent_date(k_on), np.nan), np.where(k_wd > -999, pent_date(k_wd), np.nan))
    Tfix = float(R["sams_mean"])
    Tmov = enslib.moving(amean(d["sams"]).mean(1), years, src)
    for nm, T in (("NFR11", np.full(ny, Tfix)), ("NFR11_mov_sens", Tmov)):
        ons = []
        for b in d["boxes"]:
            Pb = pentads_jul(two_years(amean(b)))
            k = nfr_rule(Pb, T.astype("f8"), -6, 66)
            ons.append(np.where(k > -999, pent_date(k), np.nan))
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.array(ons), 0) if np.isfinite(ons).any() else np.full(ny, np.nan)
        out[nm] = (med, np.full(ny, np.nan))
    gd = grid_defs(G, pos["gan"], years, src, wts["gan"], "gan")
    out["LM07"], out["B17"] = gd["LM07"], gd["B17"]
    gs = grid_defs(G, pos["sector_b17"], years, src, wts["sector_b17"], "sector")
    out["LM07_dom_sens"], out["B17_dom_sens"] = gs["LM07"], gs["B17"]
    rd = pd.read_csv(ROOT / f"data_regdef/regdef_annual_{src}.csv")
    rd = rd[rd.region == REG].set_index("year").reindex(years)
    out["exist_regdef"] = (rd.on_cal.values, rd.wd_cal.values)
    s2 = {"holo": "holo", "fut_ssp585": "ssp585", "fut_ssp245": "ssp245"}[src]
    ra = pd.read_csv(ROOT / f"tab_coherence/regional_annual_{s2}.csv")
    ra = ra[(ra["mask"] == "primary") & (ra.region == REG)].set_index("year").reindex(years)
    for k in "1234":
        out[f"exist_R{k}"] = (ra[f"R{k}on"].values + 181.0, ra[f"R{k}wd"].values + 181.0)
    a, b = out["exist_regdef_recalc"], out["exist_regdef"]
    okk = np.isfinite(b[0])
    print(src, "exist_regdef recomputed: years differing on/wd =",
          int((a[0][okk] != b[0][okk]).sum()), int((a[1][okk] != b[1][okk]).sum()), "of", int(okk.sum()))
    frames = []
    for nm, (o, w_) in out.items():
        if nm == "exist_regdef_recalc":
            continue
        frames.append(enslib.annual_frame(REG, src, nm, years, o, w_, kind="clim" if nm == "exist_R3" else "yearly"))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(HERE / f"annual_P_{src}.csv", index=False, float_format="%.3f")
    print(df.groupby("defn")[["on_dVE", "wd_dVE", "len"]].agg(["mean", "std", "count"]).round(1).to_string(), flush=True)
    print("thresholds: QM", np.round(R["thr_qm"], 2), "SAMS 0 ka mean", round(float(R["sams_mean"]), 2), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
