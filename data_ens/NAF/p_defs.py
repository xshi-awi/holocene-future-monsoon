#!/usr/bin/env python3
import sys
import numpy as np, pandas as pd
import naf_common as N
from naf_common import E

HERE = N.HERE; ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "data_regdef"))
import naf_itcz

P_LAND_EOF = N.C["regdef"]
SECT = (N.LON >= -10) & (N.LON <= 10)
RF = np.load(ROOT / "data_unified/ref/ref_fields.npz")
A2A1 = RF["a2a1_ka0"][N.C["iy"], N.C["ix"]]
DOM_AGRO = N.DOM_MAIN & (N.LAT >= 8)


def W_excl(src):
    return (50, set()) if src == "holo" else (15, {1951, 1952, 2100})


def exist_regdef(src):
    d = pd.read_csv(ROOT / f"data_regdef/regdef_annual_{src}.csv")
    d = d[d.region == "NAF"].set_index("year")
    return d


def exist_variants(src):
    return pd.read_csv(ROOT / f"data_regdef/naf_variants_{src}.csv").set_index("year")


def exist_R(src):
    s = {"holo": "holo", "fut_ssp585": "ssp585", "fut_ssp245": "ssp245"}[src]
    d = pd.read_csv(ROOT / f"tab_coherence/regional_annual_{s}.csv")
    return d[(d["mask"] == "primary") & (d.region == "NAF")].set_index("year")


LAT0KA = 8.45


def repro_regdef(src, years, reg, rows=None, fixed=None):
    if rows is None:
        rows = N.row_means(src, P_LAND_EOF)
    on = np.full(len(years), np.nan); wd = on.copy()
    lat = reg.reindex(years)["itcz_lat"].values if fixed is None else np.full(len(years), fixed)
    for i in range(len(years)):
        if np.isfinite(lat[i]) and np.isfinite(rows[i][:, np.isfinite(rows[i]).all(0)]).all():
            pr = N.at_lat(rows[i], lat[i])
            if np.isfinite(pr).all():
                on[i], wd[i] = naf_itcz.onset_withdrawal(pr)
    return on, wd


def fl06(src, years, rows, lat_split=7.5, lat_n1=20.0, L_on=20, L_wd=20, period=15.0):
    W, excl = W_excl(src)
    out = {}
    for nm, (a, b) in (("SI", (0.0, lat_split)), ("NI", (lat_split, lat_n1))):
        x = N.lowpass(N.box_mean(rows, a, b), period)
        m1 = E.moving(np.nanmean(x, 1), years, src); m2 = E.moving(np.nanmean(x ** 2, 1), years, src)
        sd = np.sqrt(np.maximum(m2 - m1 ** 2, 1e-12))
        out[nm] = (x - m1[:, None]) / sd[:, None]
    oi = out["NI"] - out["SI"]
    nxt = np.vstack([oi[1:], np.full((1, 365), np.nan)])
    ext = np.hstack([oi, nxt[:, :120]])
    on = N.first_run_vec(ext > 0, 120, 241, L_on)
    wd = np.full(len(years), np.nan)
    bad = ~np.isfinite(oi).all(1)
    on[bad] = np.nan; wd[bad] = np.nan
    return on, wd


def jump_10(series_rows, years, latS=5.0, latN=10.0, L=7, L_wd=20, smooth=10):
    s = N.runmean_cont(series_rows, smooth)
    pS = N.at_lat(s, latS); pN = N.at_lat(s, latN)
    d = pS < pN
    nxt = np.vstack([d[1:], np.zeros((1, 365), bool)])
    ext = np.hstack([d, nxt[:, :120]])
    on = N.first_run_vec(ext[:, :365], 151, 241, L)
    wd = np.full(len(years), np.nan)
    for i in np.where(np.isfinite(on))[0]:
        wd[i] = N.first_run(~ext[i], on[i] + L, 364 + 90, L_wd)
    bad = ~np.isfinite(pS).all(1) | ~np.isfinite(pN).all(1)
    on[bad] = np.nan; wd[bad] = np.nan
    return on, wd


def dunning(src, years, D, w, a2a1):
    ny, _, nc = D.shape
    clim = np.empty_like(D)
    for c0 in range(0, nc, 8):
        clim[:, :, c0:c0 + 8] = E.moving(D[:, :, c0:c0 + 8], years, src)
    ok_cell = ~(a2a1 > 1.0)
    on_c = np.full((ny, nc), np.nan); wd_c = on_c.copy()
    for i in range(1, ny - 1):
        blk = D[i - 1:i + 2]
        if not np.isfinite(blk).all() or not np.isfinite(clim[i]).all():
            continue
        st = blk.reshape(3 * 365, nc).astype("f8"); cl = clim[i].astype("f8"); pb = cl.mean(0)
        Cc = np.cumsum(cl - pb, 0); ds = Cc.argmin(0); de = Cc.argmax(0); de = np.where(de <= ds, de + 365, de)
        for c in np.where(ok_cell)[0]:
            s = 365 + ds[c] - 50; e = min(365 + de[c] + 50, 1095)
            A = np.cumsum(st[s:e, c] - pb[c]); k1 = int(A.argmin()); k2 = k1 + int(A[k1:].argmax())
            on_c[i, c] = s + k1 + 1 - 365; wd_c[i, c] = s + k2 - 365
    return N.wmedian_rows(on_c, w), N.wmedian_rows(wd_c, w), on_c, wd_c


def roll_sum(P, n):
    c = np.concatenate([np.zeros(P.shape[:-1] + (1,)), np.cumsum(P, -1)], -1)
    return c[..., n:] - c[..., :-n]


def roll_all(B, n):
    c = np.concatenate([np.zeros(B.shape[:-1] + (1,), int), np.cumsum(B, -1)], -1)
    return (c[..., n:] - c[..., :-n]) == n


def marteau(P, scale=None, win=(120, 241)):
    s = 1.0 if scale is None else scale[:, None, :]
    T = P.shape[1]
    wet = P > 1.0 * s
    p2 = np.concatenate([P[:, 1:], np.zeros_like(P[:, :1])], 1)
    w2 = np.concatenate([wet[:, 1:], np.zeros_like(wet[:, :1])], 1)
    c1 = wet & ((P >= 20.0 * s) | (w2 & (P + p2 >= 20.0 * s)))
    S7 = roll_sum(np.moveaxis(P, 1, -1), 7)
    S7 = np.moveaxis(S7, -1, 1)
    low = S7 < 5.0 * (s if scale is None else s)
    lowc = np.concatenate([np.zeros((P.shape[0], 1, P.shape[2]), int), np.cumsum(low, 1)], 1)
    d = np.arange(T - 21)
    nlow = lowc[:, d + 15] - lowc[:, d + 1]
    ok = c1[:, :T - 21] & (nlow == 0)
    ok[:, :win[0]] = False; ok[:, win[1] + 1:] = False
    return np.where(ok.any(1), ok.argmax(1), np.nan)


def sivakumar(P, scale=None, win_on=(120, 273), start_end=243):
    s = 1.0 if scale is None else scale[:, None, :]
    T = P.shape[1]
    S3 = np.moveaxis(roll_sum(np.moveaxis(P, 1, -1), 3), -1, 1)
    dry = P < 1.0 * s
    D8 = np.moveaxis(roll_all(np.moveaxis(dry, 1, -1), 8), -1, 1)
    dc = np.concatenate([np.zeros((P.shape[0], 1, P.shape[2]), int), np.cumsum(D8, 1)], 1)
    d = np.arange(T - 31)
    nd = dc[:, d + 24] - dc[:, d + 1]
    ok = (S3[:, :T - 31] >= 20.0 * s) & (nd == 0)
    ok[:, :win_on[0]] = False; ok[:, win_on[1] + 1:] = False
    on = np.where(ok.any(1), ok.argmax(1), np.nan)
    D20 = np.moveaxis(roll_all(np.moveaxis(dry, 1, -1), 20), -1, 1)
    e_ok = np.zeros_like(D20); e_ok[:, :-1] = D20[:, 1:]
    e_ok[:, :start_end] = False
    end = np.where(e_ok.any(1), e_ok.argmax(1), np.nan).astype(float)
    return on, end


def append_next(D, n=60):
    nxt = np.concatenate([D[1:, :n], np.full((1, n) + D.shape[2:], np.nan, D.dtype)], 0)
    return np.concatenate([D, nxt], 1)


def agro(src, years):
    D = N.sub(src, DOM_AGRO); w = N.W[DOM_AGRO]
    Pn = append_next(D, 60).astype("f8")
    ann = np.nanmean(D, 1)
    yh = N.years("holo")
    if src == "holo":
        ka0 = np.nanmean(ann[(years >= 9701) & (years <= 9800)], 0)
    else:
        Dh = N.sub("holo", DOM_AGRO)
        ka0 = np.nanmean(Dh[(yh >= 9701) & (yh <= 9800)], (0, 1)); del Dh
    rel = E.moving(ann, years, src) / ka0[None, :]
    out = {}
    for tag, sc in (("", None), ("_rel_sens", rel)):
        m_on = marteau(Pn, sc)
        s_on, s_end = sivakumar(Pn, sc)
        bad = ~np.isfinite(D).all((1, 2))
        for a in (m_on, s_on, s_end):
            a[bad] = np.nan
        out["Marteau09" + tag] = (N.wmedian_rows(m_on, w), np.full(len(years), np.nan), m_on)
        out["Sivakumar88" + tag] = (N.wmedian_rows(s_on, w), N.wmedian_rows(s_end, w), s_on, s_end)
    return out


def run(src):
    years = N.years(src)
    frames, log = [], []

    def add(name, on, wd, kind="yearly"):
        frames.append(E.annual_frame("NAF", src, name, years, on, wd, kind=kind))

    reg = exist_regdef(src)
    add("exist_regdef", reg.reindex(years)["on_cal"].values, reg.reindex(years)["wd_cal"].values)
    rows_eof = N.row_means(src, P_LAND_EOF)
    on_r, wd_r = repro_regdef(src, years, reg, rows_eof)
    on_f, wd_f = repro_regdef(src, years, reg, rows_eof, fixed=LAT0KA)
    if src != "holo":
        on_f[years < 1951] = np.nan; wd_f[years < 1951] = np.nan
    a, b = reg.reindex(years)["on_cal"].values, reg.reindex(years)["wd_cal"].values
    ok = np.isfinite(a)
    log.append(f"{src}: exist_regdef recomputed from grid: onset differs in {int((on_r[ok] != a[ok]).sum())} of "
               f"{ok.sum()} years, withdrawal in {int(((wd_r[ok] != b[ok]) & np.isfinite(b[ok])).sum())} "
               f"(max |d| on {np.nanmax(np.abs(on_r[ok] - a[ok])):.0f}, wd {np.nanmax(np.abs(wd_r[ok] - b[ok])):.0f})")
    add("exist_regdef_lat0ka_sens", on_f, wd_f)
    v = exist_variants(src).reindex(years)
    add("exist_regdef_VEwin_sens", v["on_Uve"].values, v["wd_Uve"].values)
    add("exist_regdef_ruleP_sens", v["on_P"].values, v["wd_P"].values)
    if src != "holo":
        add("exist_regdef_lat1550_sens", v["on_Uf15"].values, v["wd_Uf15"].values)
        add("exist_regdef_latmov_sens", v["on_Umov"].values, v["wd_Umov"].values)

    R = exist_R(src).reindex(years)
    for k in "1234":
        add(f"exist_R{k}", R[f"R{k}on"].values, R[f"R{k}wd"].values, kind="clim" if k == "3" else "yearly")

    rows_all = N.row_means(src, SECT)
    on, wd = fl06(src, years, rows_all); add("FL06", on, wd)
    on, wd = fl06(src, years, N.row_means(src, SECT & N.LAND)); add("FL06_land_sens", on, wd)
    on, wd = jump_10(rows_all, years); add("SJ10", on, wd)
    on, wd = jump_10(N.row_means(src, SECT, func=lambda x: (x >= 1.0).astype("f8")), years); add("LeB02", on, wd)
    on, wd = jump_10(rows_all, years, latS=5.0, latN=15.0); add("SJ15_sens", on, wd)

    for dom, tag in ((N.DOM_MAIN, ""), (N.DOM_SENS, "_dom_sens")):
        D = N.sub(src, dom); w = N.W[dom]
        on, wd, oc, wc = dunning(src, years, D, w, A2A1[dom]); add("Dunning16" + tag, on, wd)
        np.savez_compressed(HERE / f"cache_dunning{tag}_{src}.npz", on=oc.astype("f4"), wd=wc.astype("f4"))
        del D
    for k, vals in agro(src, years).items():
        add(k, vals[0], vals[1])
        log.append(f"{src}: {k} share of cell-years with an onset {np.isfinite(vals[2]).mean():.2f}, "
                   f"on the 1 May search start {np.mean(vals[2] == 120):.2f}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(HERE / f"p_annual_{src}.csv", index=False, float_format="%.3f")
    with open(HERE / f"repro_{src}.txt", "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))
    print(df.groupby("defn")[["on_dVE", "wd_dVE", "len"]].agg(["mean", lambda s: np.isfinite(s).mean()]).round(2).to_string())


if __name__ == "__main__":
    for s in (sys.argv[1:] or N.SRCS):
        run(s)
