#!/usr/bin/env python3
import sys
import numpy as np, pandas as pd
from scipy import stats
import naf_common as N
from naf_common import E

HERE = N.HERE; ROOT = HERE.parent.parent
MIN_VALID = 0.75
PER_CONS = ["holo", "holo75", "fut585", "fut245", "fut585r", "fut245r", "holo33"]
VARS = ["on_dVE", "wd_dVE", "len"]

DOI = {
    "Shi25": "10.1029/2024PA004999", "NM16": "10.1002/2016GL068409", "SA14": "10.1007/s00382-014-2099-3",
    "ZW08": "10.1002/joc.1659", "B17": "10.3389/feart.2017.00014", "FL06": "10.1029/2005JD007019",
    "F15": "10.1175/JCLI-D-15-0265.1", "SJ03": "10.1175/1520-0442(2003)016<3407:TWAMDP>2.0.CO;2",
    "LeB02": "10.1175/1520-0442(2002)015<0187:RVIWAD>2.0.CO;2", "D16": "10.1002/2016JD025428",
    "JM25": "10.1175/JHM-D-24-0067.1", "LM01": "10.1175/1520-0442(2001)014<4308:IVOTRS>2.0.CO;2",
    "M09": "10.1175/2008JCLI2383.1", "S88": "10.1016/0168-1923(88)90039-1", "NRM14": "10.1002/2013GL058155",
    "ZL04": "10.1175/1520-0442(2004)017<2241:GUMOAR>2.0.CO;2", "F08": "10.1002/joc.1674",
}
ALLP = "holo (8.3 ka-1950), fut_ssp585, fut_ssp245 (1951-2100)"
SSPM = "fut_ssp585, fut_ssp245 (1951-2100)"
DOM_ITCZ = "West African land mask of Shi et al. 2025 (15W-20E), zonal mean at the EOF ITCZ latitude (holo: per century; SSP: 8.88N/8.63N)"
DEFS = [
    ("exist_regdef", "P", "main", "ITCZ northward-jump definition of Shi et al. 2025: max 20-day increase of 10-day mean rain at the EOF1 ITCZ latitude (day 142-198, as in the Shi et al. 2025 code); withdrawal = first 20-day run < 2 mm/day",
     DOM_ITCZ, "Shi et al. 2025 Paleoceanogr. Paleoclimatol. / Shi et al. 2025 code", "Shi25",
     "2 mm/day withdrawal threshold as in Shi et al. 2025 (reference member)", ALLP),
    ("exist_regdef_VEwin_sens", "P", "sens", "exist_regdef with the onset search window shifted with each year's VE", DOM_ITCZ,
     "data_regdef/naf_variants", "Shi25", "", ALLP),
    ("exist_regdef_ruleP_sens", "P", "sens", "exist_regdef with the paper-text onset (day before max 1-day increase, 1 Jun-31 Jul)", DOM_ITCZ,
     "data_regdef/naf_variants", "Shi25", "", ALLP),
    ("exist_regdef_lat0ka_sens", "P", "sens", "exist_regdef measured at the fixed 0 ka ITCZ latitude 8.45N in every year (separates the moving gauge)", DOM_ITCZ,
     "this folder (p_defs.py)", "Shi25", "", ALLP),
    ("exist_regdef_lat1550_sens", "P", "sens", "exist_regdef with the ITCZ latitude from 2015-2100 only (9.18N/8.78N)", DOM_ITCZ,
     "data_regdef/naf_variants", "Shi25", "", SSPM),
    ("exist_regdef_latmov_sens", "P", "sens", "exist_regdef with a 31-yr moving-window ITCZ latitude", DOM_ITCZ,
     "data_regdef/naf_variants", "Shi25", "", SSPM),
    ("exist_R1", "P", "main", "Unified R1: area-mean cumulative anomaly vs moving annual mean (Noska & Misra 2016 type)",
     "primary (0 ka W&D) & NAF sector 0-20N 30W-30E (169 cells, land+ocean)", "Noska & Misra 2016 GRL", "NM16", "none (relative)", ALLP),
    ("exist_R2", "P", "main", "Unified R2: 20 % / 80 % of the frame-year total (fractional accumulation)",
     "primary & NAF sector (169 cells)", "Sperber & Annamalai 2014 Clim. Dyn.", "SA14", "fractions, no mm", ALLP),
    ("exist_R3", "P", "main", "Unified R3: Zhang & Wang RR >= 5 mm/day on moving climatologies, area-weighted median (kind clim)",
     "primary & b17ok & NAF sector (169 cells)", "Zhang & Wang 2008 IJC", "ZW08",
     "absolute 5 mm/day relative to January: rain changes leak into timing", ALLP),
    ("exist_R4", "P", "main", "Unified R4: grid-point cumulative anomaly (B17 core), area-weighted median",
     "primary & b17ok & NAF sector (169 cells)", "Bombardi et al. 2017 Front. Earth Sci.", "B17", "none (relative)", ALLP),
    ("FL06", "P", "main", "WAMOI: standardised NI (7.5-20N) minus SI (0-7.5N), 15-day low-pass; onset = first day of a >= 20-day positive run (1 May-30 Aug)",
     "10W-10E zonal band, land+ocean", "Fontaine & Louvet 2006 JGR (also described in Fitzpatrick et al. 2015 Table 1 and Fontaine et al. 2008)", "FL06",
     "standardised with moving-window mean/SD of all days (standardisation defined in this study); daily instead of pentads", ALLP),
    ("FL06_land_sens", "P", "sens", "FL06 with land cells only", "10W-10E land", "as FL06", "FL06", "", ALLP),
    ("SJ10", "P", "main", "Objective Sultan & Janicot jump: 10-day mean rain at 5N below 10N for >= 7 days (1 Jun-30 Aug); withdrawal = first >= 20-day reversal (defined in this study)",
     "10W-10E zonal band, land+ocean, linear in latitude", "Fitzpatrick et al. 2015 J. Climate (SJ_10 of Sultan & Janicot 2003)", "F15",
     "no threshold; fails where the model rain belt never leaves the coast", ALLP),
    ("SJ15_sens", "P", "sens", "SJ_15 (5N vs 15N)", "10W-10E zonal band", "Fitzpatrick et al. 2015", "F15", "", ALLP),
    ("LeB02", "P", "main", "Rain-event frequency jump (Le Barbe et al. 2002) made objective like SJ_10: 10-day mean wet-day (>= 1 mm) frequency at 10N above 5N for >= 7 days",
     "10W-10E zonal band, land+ocean", "Le Barbe et al. 2002 J. Climate (objective rule defined in this study, as SJ_10 of Fitzpatrick et al. 2015)", "LeB02",
     "wet day >= 1 mm/day replaces >= 1 mm, >= 3 h events (no sub-daily data)", ALLP),
    ("Dunning16", "P", "main", "Grid-point cumulative anomaly in climatological windows ds-50..de+50, area-weighted median",
     "DOM_MAIN: primary & land & 0-20N & 15W-20E (61 cells, 2.8-12.1N)", "Dunning et al. 2016 JGR", "D16",
     "none (relative); moving climatology 101/31 yr", ALLP),
    ("Dunning16_dom_sens", "P", "sens", "Dunning16 on primary & land north of the equator to 40E (105 cells)", "DOM_SENS",
     "Dunning et al. 2016", "D16", "", ALLP),
    ("JM25", "P", "main", "Grid-point Liebmann-Marengo (calendar year, min/max of cumulative anomaly) with a 101-member +-31-day perturbation ensemble, area-weighted median",
     "DOM_MAIN (61 cells)", "Jayasankar & Misra 2025 J. Hydrometeor.", "JM25", "none (relative)", ALLP),
    ("LM01grid_sens", "P", "sens", "JM25 without perturbation (plain grid-point LM01 on calendar years)", "DOM_MAIN",
     "Liebmann & Marengo 2001 J. Climate", "LM01", "", ALLP),
    ("Marteau09", "P", "main", "Agronomic onset: first rainy day (> 1 mm) of 1-2 rainy days totalling >= 20 mm, no 7-day spell < 5 mm in the next 20 days (1 May-30 Aug); no withdrawal",
     "DOM_AGRO: DOM_MAIN north of 8N (34 cells; model analogue of the Sudano-Sahel)", "Marteau et al. 2009 J. Climate (also described in Fitzpatrick et al. 2015 Table 2)", "M09",
     "original mm thresholds (met regularly in these cells); fixed in time, so rain changes leak into timing", ALLP),
    ("Marteau09_rel_sens", "P", "sens", "Marteau09 with thresholds x (moving annual mean / 0 ka annual mean) per cell", "DOM_AGRO",
     "as Marteau09", "M09", "relative thresholds remove the rain-amount leak", ALLP),
    ("Sivakumar88", "P", "main", "Agronomic: onset = first day after 1 May with 3-day total >= 20 mm and no > 7-day dry spell in the next 30 days; end = first day after 1 Sep followed by 20 dry days",
     "DOM_AGRO (34 cells)", "Sivakumar 1988 Agric. For. Meteorol. (onset also described in Fitzpatrick et al. 2015 / Ati et al. 2002)", "S88",
     "original mm; dry day < 1 mm (model drizzle); fixed in time", ALLP),
    ("Sivakumar88_rel_sens", "P", "sens", "Sivakumar88 with relative thresholds", "DOM_AGRO", "as Sivakumar88", "S88", "", ALLP),
]


def defs_table():
    rows = []
    for d in DEFS:
        rows.append(dict(defn=d[0], family=d[1], role=d[2], short_desc=d[3], domain=d[4], source=d[5],
                         doi=DOI[d[6]], threshold_note=d[7],
                         periods_available=d[8]))
    return pd.DataFrame(rows)


def wl02_window(Pc, w):
    f = np.fft.rfft(Pc, axis=-2); f[..., 13:, :] = 0
    r = np.fft.irfft(f, 73, axis=-2)
    rr = r - r[..., 0:6, :].mean(-2, keepdims=True)
    wet = rr >= 5.0; has = wet.any(-2)
    on = np.where(has, wet.argmax(-2) * 5 + 2, np.nan)
    peak = r.argmax(-2)
    p = np.arange(73).reshape((1,) * (r.ndim - 2) + (73, 1))
    after = (p > np.expand_dims(peak, -2)) & ~wet
    wd = np.where(has & after.any(-2), after.argmax(-2) * 5 + 2, np.nan)
    if on.ndim == 1:
        return N.wmedian(on, w), N.wmedian(wd, w)
    return (np.array([N.wmedian(o, w) for o in on]), np.array([N.wmedian(x, w) for x in wd]))


R3SEL = N.PRIM & N.C["b17ok"] & (N.LAT >= 0) & (N.LAT < 20) & (N.LON < 30)


def r3_window(src, yrs, rng, nb=1000):
    years = N.years(src); g = N.grid(src)
    i = np.where(np.isin(years, yrs))[0]
    P = np.asarray(g[i[0]:i[-1] + 1][:, :, R3SEL], "f8")[np.isin(years[i[0]:i[-1] + 1], yrs)]
    P = P[np.isfinite(P).all((1, 2))]
    Pp = P.reshape(len(P), 73, 5, -1).mean(2)
    n = len(Pp); w = N.W[R3SEL]
    on, wd = wl02_window(Pp.mean(0), w)
    cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=nb)
    reps = (cnt @ Pp.reshape(n, -1) / n).reshape((nb,) + Pp.shape[1:])
    ron, rwd = wl02_window(reps, w)
    infl = n / E.sigtest.neff((Pp[:, 24:55, :] @ (w / w.sum())).mean(1))
    ve = np.mean(E.ve(np.asarray(yrs)[np.isin(yrs, years[i])], src))
    return dict(n_eff=n / infl, on=on, wd=wd, ve=ve, var_on=np.nanvar(ron, ddof=1) * infl,
                var_wd=np.nanvar(rwd, ddof=1) * infl, var_len=np.nanvar(rwd - ron, ddof=1) * infl)


def wyears(w):
    return np.arange(E.WIN[w][1], E.WIN[w][2] + 1)


def r3_key(w, src):
    return {"fut_ssp585": "fut585", "fut_ssp245": "fut245"}[src] if w == "fut" else w


R3_OFFICIAL = ("ka0", "ka80", "ka75", "recent", "fut585", "fut245")


def r3_official(rf):
    sys.path.insert(0, str(ROOT / "data_unified"))
    from unified import HoloReader, zw08, NY, NX
    cache = HERE / "cache_r3_official.npz"
    Cc = dict(np.load(cache)) if cache.exists() else {}
    need = [k for k in R3_OFFICIAL if f"zwon_{k}" not in rf.files]
    todo = [k for k in need + ["ka0", "ka75"] if f"zwon_{k}" not in Cc]
    if todo:
        rd = HoloReader()
        for k in todo:
            src, a, b = E.WIN[k]
            assert src == "holo", k
            acc = np.zeros((365, NY, NX), "f8"); n = 0
            for y in range(a, b + 1):
                x = rd.read(y)
                if x is None:
                    continue
                acc += x; n += 1
            on, wd = zw08((acc / n).astype("f4"))
            Cc[f"zwon_{k}"], Cc[f"zwwd_{k}"], Cc[f"n_{k}"] = on, wd, n
            print("R3 official window", k, a, b, "years", n, flush=True)
        np.savez_compressed(cache, **Cc)
    out = {k: (rf[f"zwon_{k}"], rf[f"zwwd_{k}"]) if k not in need else (Cc[f"zwon_{k}"], Cc[f"zwwd_{k}"])
           for k in R3_OFFICIAL}
    return out, Cc


def r3_deltas():
    rng = np.random.default_rng(20261115)
    rf = np.load(ROOT / "data_unified/ref/ref_fields.npz")
    sys.path.insert(0, str(ROOT / "data_unified"))
    from unified import region_box, W2D
    mk = np.load(ROOT / "data_unified/ref/masks.npz")
    cfull = region_box("NAF") & mk["primary"] & mk["b17ok"]
    maps, Cc = r3_official(rf)
    off = {k: (N.wmedian(on[cfull], W2D[cfull]), N.wmedian(wd[cfull], W2D[cfull])) for k, (on, wd) in maps.items()}
    rchk = {}
    for k in ("ka0", "ka75"):
        a_on, a_wd = rf[f"zwon_{k}"][cfull], rf[f"zwwd_{k}"][cfull]
        b_on, b_wd = Cc[f"zwon_{k}"][cfull], Cc[f"zwwd_{k}"][cfull]
        same = lambda u, v: (u == v) | (np.isnan(u) & np.isnan(v))
        rchk[k] = (int((~same(a_on, b_on)).sum()), int((~same(a_wd, b_wd)).sum()), int(cfull.sum()))
    win = {"ka0": ("holo", wyears("ka0")), "ka75": ("holo", wyears("ka75")),
           "recent": ("fut_ssp585", wyears("recent")), "fut585": ("fut_ssp585", wyears("fut")),
           "fut245": ("fut_ssp245", wyears("fut")), "h33e": ("holo", E.H33_EARLY), "h33l": ("holo", E.H33_LATE),
           "ka80": ("holo", wyears("ka80"))}
    S = {k: r3_window(s, y, rng) for k, (s, y) in win.items()}
    chk = {k: (S[k]["on"], S[k]["wd"], off[k]) for k in off}
    pers = {per: (r3_key(wa, sa), r3_key(wb, sb)) for per, (wa, sa, wb, sb) in E.PERIODS.items()}
    pers["holo33"] = ("h33l", "h33e")
    rows = []
    for per, (a, b) in pers.items():
        A, B = S[a], S[b]
        oa = off.get(a, (A["on"], A["wd"])); ob = off.get(b, (B["on"], B["wd"]))
        if per == "holo33":
            oa, ob = (A["on"], A["wd"]), (B["on"], B["wd"])
        for v, da, db, qa, qb in (("on_dVE", oa[0] - A["ve"], ob[0] - B["ve"], A["var_on"], B["var_on"]),
                                  ("wd_dVE", oa[1] - A["ve"], ob[1] - B["ve"], A["var_wd"], B["var_wd"]),
                                  ("len", oa[1] - oa[0], ob[1] - ob[0], A["var_len"], B["var_len"])):
            se = np.sqrt(qa + qb); d = db - da
            dof = (qa + qb) ** 2 / (qa ** 2 / (A["n_eff"] - 1) + qb ** 2 / (B["n_eff"] - 1)) if se > 0 else np.nan
            p = float(2 * stats.t.sf(abs(d) / se, dof)) if se > 0 else (1.0 if d == 0 else 0.0)
            rows.append(dict(defn="exist_R3", kind="clim", period=per, var=v, delta=d, se=se, p=p,
                             neff_ref=A["n_eff"], neff_new=B["n_eff"], mean_ref=da, mean_new=db))
    return pd.DataFrame(rows), chk, rchk


def load_annual(src):
    parts = [pd.read_csv(HERE / f"p_annual_{src}.csv")]
    for f in (f"jm25_annual_{src}.csv",):
        if (HERE / f).exists():
            parts.append(pd.read_csv(HERE / f))
    return pd.concat(parts, ignore_index=True)


def valid_share(df):
    out = {}
    wins = {w: ((None if s == "fut" else s), a, b) for w, (s, a, b) in E.WIN.items()}
    for d, g in df.groupby("defn"):
        for w, (s, a, b) in wins.items():
            for src in (["holo"] if s else ["fut_ssp585", "fut_ssp245"]):
                x = g[(g.src == src) & (g.year >= a) & (g.year <= b)]
                for v in VARS:
                    out[(d, w, src, v)] = np.isfinite(x[v]).mean() if len(x) else np.nan
        h = g[g.src == "holo"]
        for w, yy in (("h33e", E.H33_EARLY), ("h33l", E.H33_LATE)):
            x = h[h.year.isin(yy)]
            for v in VARS:
                out[(d, w, "holo", v)] = np.isfinite(x[v]).sum() / len(yy) if len(x) else np.nan
    return out


PWIN = {per: ((wa, sa), (wb, sb)) for per, (wa, sa, wb, sb) in E.PERIODS.items()}
PWIN["holo33"] = (("h33l", "holo"), ("h33e", "holo"))


def main():
    D = defs_table(); fam = D.set_index("defn")["family"]; role = D.set_index("defn")["role"]
    allA = []
    for s in N.SRCS:
        a = load_annual(s)
        a.to_csv(HERE / f"annual_{s}.csv", index=False, float_format="%.3f")
        allA.append(a)
    A = pd.concat(allA, ignore_index=True)
    missing = set(A.defn.unique()) - set(D.defn)
    assert not missing, missing
    D = D[D.defn.isin(A.defn.unique())]
    D.to_csv(HERE / "defs.csv", index=False)

    dl = E.deltas(A)
    r3, chk, rchk = r3_deltas()
    dl = pd.concat([dl[dl.defn != "exist_R3"], r3], ignore_index=True)
    vs = valid_share(A)
    vr, vn = [], []
    for _, r in dl.iterrows():
        (wa, sa), (wb, sb) = PWIN[r.period]
        vr.append(vs.get((r.defn, wa, sa, r["var"]), np.nan)); vn.append(vs.get((r.defn, wb, sb, r["var"]), np.nan))
    dl["valid_ref"], dl["valid_new"] = vr, vn
    dl.loc[dl.defn == "exist_R3", ["valid_ref", "valid_new"]] = 1.0
    bad = (dl.valid_ref < MIN_VALID) | (dl.valid_new < MIN_VALID)
    dl.loc[bad, ["delta", "se", "p"]] = np.nan
    dl["family"] = dl.defn.map(fam); dl["role"] = dl.defn.map(role)
    dl = dl.sort_values(["period", "var", "family", "defn"])
    dl.to_csv(HERE / "deltas.csv", index=False, float_format="%.4g")

    rows = []
    for per in PER_CONS:
        for v in VARS:
            for st, fams in (("P", ["P"]),):
                x = dl[(dl.period == per) & (dl["var"] == v) & (dl.role == "main") & dl.family.isin(fams)]
                x = x[np.isfinite(x.delta)]
                n = len(x); npos = int((x.delta > 0).sum()); nneg = int((x.delta < 0).sum())
                rg = dl[(dl.period == per) & (dl["var"] == v) & (dl.defn == "exist_regdef")]
                rows.append(dict(period=per, var=v, set=st, n=n, n_pos=npos, n_neg=nneg,
                                 n_sig_pos=int(((x.delta > 0) & (x.p < 0.05)).sum()),
                                 n_sig_neg=int(((x.delta < 0) & (x.p < 0.05)).sum()),
                                 sign_agree=max(npos, nneg) / n if n else np.nan,
                                 median=x.delta.median() if n else np.nan,
                                 iqr=(x.delta.quantile(0.75) - x.delta.quantile(0.25)) if n else np.nan,
                                 min=x.delta.min() if n else np.nan, max=x.delta.max() if n else np.nan,
                                 regdef_delta=rg.delta.iloc[0] if len(rg) else np.nan,
                                 regdef_p=rg.p.iloc[0] if len(rg) else np.nan,
                                 members=";".join(f"{d}:{dd:+.1f}{'*' if pp < 0.05 else ''}" for d, dd, pp in zip(x.defn, x.delta, x.p))))
    C = pd.DataFrame(rows)
    C.to_csv(HERE / "consistency.csv", index=False, float_format="%.3f")

    corr(A, D)
    plot(dl, D)
    with open(HERE / "repro_check.txt", "w") as f:
        for s in N.SRCS:
            if (HERE / f"repro_{s}.txt").exists():
                f.write(open(HERE / f"repro_{s}.txt").read())
        fr = ROOT / "tab_coherence/regdef_deltas.csv"
        ref = pd.read_csv(fr) if fr.exists() else pd.DataFrame(columns=["region", "period"])
        ref = ref[ref.region == "NAF"]
        pm = {"holocene": ("holo", "holo75"), "hist": ("hist",), "ssp585": ("fut585",), "ssp245": ("fut245",)}
        for _, r in ref.iterrows():
            for per in pm[r.period]:
                for v, c in (("on_dVE", "on_dVE"), ("wd_dVE", "wd_dVE"), ("len", "len_dVE")):
                    m = dl[(dl.defn == "exist_regdef") & (dl.period == per) & (dl["var"] == v)].iloc[0]
                    f.write(f"exist_regdef {per} {v}: here {m.delta:+.3f} se {m.se:.3f} p {m.p:.3f} | "
                            f"tab_coherence/regdef_deltas {r.period} {r[c]:+.3f} se {r[c + '_se']:.3f} p {r[c + '_p']:.3f}\n")
        for k, (o, w, off) in chk.items():
            f.write(f"R3 window {k}: subset (143 cells) on/wd {o:.1f}/{w:.1f}, official (169 cells) {off[0]:.1f}/{off[1]:.1f}\n")
        for k, (a, b, n) in rchk.items():
            f.write(f"R3 official {k} recomputed here as prepass.py: cells differing from ref_fields.npz on {a}, wd {b} of {n}\n")
    print(C[["period", "var", "set", "n", "n_pos", "n_neg", "n_sig_pos", "n_sig_neg", "sign_agree", "median", "iqr", "regdef_delta"]].to_string())


def itcz_centroid(src):
    rows = N.row_means(src, N.C["regdef"])
    s = (N.ROWS > 0) & (N.ROWS < 20)
    ja = np.nanmean(rows[:, 181:243][:, :, s], 1)
    return (ja * N.ROWS[s]).sum(1) / ja.sum(1)


def corr(A, D):
    main = D[D.role == "main"]
    kind = A.groupby("defn").kind.first()
    out = []
    H = A[A.src == "holo"]
    piv = {v: H.pivot_table(index="year", columns="defn", values=v) for v in ("on_dVE", "wd_dVE")}
    F = A[(A.src == "fut_ssp585") & (A.year >= 1953) & (A.year <= 2099)]
    pivf = {v: F.pivot_table(index="year", columns="defn", values=v) for v in ("on_dVE", "wd_dVE")}
    ch = pd.Series(itcz_centroid("holo"), index=N.years("holo"))
    cf = pd.Series(itcz_centroid("fut_ssp585"), index=N.years("fut_ssp585"))
    for v in ("on_dVE", "wd_dVE"):
        piv[v]["diag_ITCZlat_JA"] = ch.reindex(piv[v].index)
        pivf[v]["diag_ITCZlat_JA"] = cf.reindex(pivf[v].index)
    yh = N.years("holo")
    for v in ("on_dVE", "wd_dVE"):
        P = piv[v].reindex(yh)
        an = P - pd.DataFrame(E.moving(P.values, yh, "holo"), index=P.index, columns=P.columns)
        cy = (np.minimum(yh // 100 * 100, 9700))
        cent = P.groupby(cy).mean()
        cnt = P.groupby(cy).count()
        cent = cent.where(cnt >= 50)
        Pf = pivf[v]
        names = [d for d in main.defn if d in P.columns or d in Pf.columns] + ["diag_ITCZlat_JA"]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for scale, M, allow_clim in (("holo_iav", an, False), ("holo_cent", cent, True), ("ssp585_yearly", Pf, False)):
                    if a not in M.columns or b not in M.columns:
                        continue
                    if not allow_clim and (kind.get(a) == "clim" or kind.get(b) == "clim"):
                        continue
                    ok = np.isfinite(M[a]) & np.isfinite(M[b])
                    if ok.sum() < 10:
                        continue
                    r = np.corrcoef(M[a][ok], M[b][ok])[0, 1]
                    out.append(dict(var=v, scale=scale, defn_a=a, defn_b=b, r=r, n=int(ok.sum())))
    pd.DataFrame(out).to_csv(HERE / "corr.csv", index=False, float_format="%.3f")


def plot(dl, D):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT / "data_unified"))
    pers = ["holo", "holo75", "fut585", "fut245", "fut585r"]
    titles = {"holo": "8 ka − 0 ka", "holo75": "7.5 ka − 0 ka (SI)", "fut585": "SSP5-8.5 2070–2099 − 0 ka", "fut245": "SSP2-4.5 2070–2099 − 0 ka",
              "fut585r": "SSP5-8.5 2070–2099 − 1985–2014"}
    vlab = {"on_dVE": "onset (days)", "wd_dVE": "withdrawal (days)", "len": "season length (days)"}
    col = {"P": "#1f5fa8"}
    order = [d for d in D.defn if D.set_index("defn").loc[d, "role"] == "main"] + \
            [d for d in D.defn if D.set_index("defn").loc[d, "role"] == "sens"]
    fam = D.set_index("defn")["family"]; role = D.set_index("defn")["role"]
    fig, axs = plt.subplots(3, len(pers), figsize=(3.75 * len(pers), 11), sharey=True)
    ypos = {d: -i for i, d in enumerate(order)}
    for j, per in enumerate(pers):
        for i, v in enumerate(VARS):
            ax = axs[i, j]
            x = dl[(dl.period == per) & (dl["var"] == v)].set_index("defn")
            for d in order:
                if d not in x.index or not np.isfinite(x.loc[d, "delta"]):
                    continue
                r = x.loc[d]; c = col[fam[d]]; mf = c if role[d] == "main" else "white"
                ax.errorbar(r.delta, ypos[d], xerr=1.96 * r.se if np.isfinite(r.se) else None, fmt="o", color=c,
                            mfc=mf, ms=5 if d == "exist_regdef" or role[d] == "main" else 4, capsize=2, lw=1)
                if d == "exist_regdef":
                    ax.axvline(r.delta, color="0.6", lw=0.8, ls=":")
            ax.axvline(0, color="k", lw=0.6)
            ax.axhline(-(sum(role[order] == "main") - 0.5), color="0.8", lw=0.6)
            if i == 0:
                ax.set_title(titles[per], fontsize=10)
            ax.set_xlabel(vlab[v] if i == 2 else "")
            if j == 0:
                ax.set_ylabel(vlab[v])
            ax.grid(axis="x", color="0.9", lw=0.5)
    axs[0, 0].set_yticks([ypos[d] for d in order]); axs[0, 0].set_yticklabels(order)
    for ax in axs.flat:
        ax.tick_params(axis="y", labelsize=7); ax.tick_params(axis="x", labelsize=8)
    hs = [plt.Line2D([], [], marker="o", ls="", color=c, label="P (rain)")
          for f, c in col.items()]
    hs.append(plt.Line2D([], [], marker="o", ls="", color="0.4", mfc="white", label="sensitivity (not voting)"))
    hs.append(plt.Line2D([], [], color="0.6", ls=":", label="exist_regdef (ITCZ northward-jump definition)"))
    fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle("NAF onset/withdrawal ensemble: change ± 1.96 se (days after VE). "
                 "No marker: not defined, or no date in > 25 % of a window's years", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(HERE / "ens_NAF.png", dpi=130)


if __name__ == "__main__":
    main()
