#!/usr/bin/env python3
import os, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_ens"))
import enslib as E
import sigtest

REG = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
NHR, SHR = REG[:5], REG[5:]
EV82 = (1608, 1682)
REF = (9701, 9800)
CACHE = Path(os.environ.get("SCRATCH_CACHE", "tab_range_cache"))
SCN = {"ssp585": "fut_ssp585", "ssp245": "fut_ssp245"}
CONFIGS = [(30, 30, "excl"), (30, 30, "incl"), (20, 20, "excl"), (50, 50, "excl"), (30, 10, "excl")]
IVARS = {"summer_pr": "pct", "annual_pr": "pct", "sdii": "pct", "rx1day": "pct", "rx5day": "pct",
         "r95ptot": "abs", "p99freq": "abs", "cdd": "abs"}


def windows(years, L, step, ev82):
    out = []
    for a in range(1500, 9801 - L + 1, step):
        b = a + L - 1
        if ev82 == "excl" and not (b < EV82[0] or a > EV82[1]):
            continue
        out.append((a, b))
    return out


def win_means(s, wins, L):
    v = []
    for a, b in wins:
        x = s.loc[a:b].dropna()
        v.append(x.mean() if len(x) >= np.ceil(2 * L / 3) else np.nan)
    return np.array(v)


def position(h, f):
    h = h[np.isfinite(h)]
    lo, hi = h.min(), h.max()
    out = dict(nwin=len(h), hmin=lo, hmax=hi, hp05=np.quantile(h, .05), hp95=np.quantile(h, .95), fut=f,
               pctl=100 * np.mean(h < f), outside=bool(f > hi or f < lo),
               beyond=f - hi if f > hi else (f - lo if f < lo else 0.0))
    return out


def _lam_one(args):
    r, src = args
    fn = CACHE / f"lam_{r}_{src}.csv.gz"
    if fn.exists():
        return
    A = pd.read_csv(ROOT / f"data_ens/{r}/annual_{src}.csv")
    A = A[A.kind == "yearly"]
    rows = []
    for d, g in A.groupby("defn"):
        g = g.sort_values("year")
        rec = dict(year=g.year.values, defn=d)
        for k in ("on", "wd"):
            rec[f"{k}_lamd"] = E.solar_lon(g[f"{k}_cal"].values.astype(float), g.year.values, src) * 365.2422 / 360
        rows.append(pd.DataFrame(rec))
    pd.concat(rows).to_csv(fn, index=False, float_format="%.3f")


def timing_tables():
    M = pd.read_csv(ROOT / "tab_ens/members.csv")
    V = M[M.vote & (M.family == "P")][["region", "defn"]].drop_duplicates()
    CACHE.mkdir(parents=True, exist_ok=True)
    with Pool(4) as p:
        p.map(_lam_one, [(r, s) for r in REG for s in ("holo", "fut_ssp585", "fut_ssp245")])
    rows = []
    for r in REG:
        keep = set(V[V.region == r].defn)
        T = {}
        for src in ("holo", "fut_ssp585", "fut_ssp245"):
            a = pd.read_csv(ROOT / f"data_ens/{r}/annual_{src}.csv")
            a = a[(a.kind == "yearly") & a.defn.isin(keep)]
            l = pd.read_csv(CACHE / f"lam_{r}_{src}.csv.gz")
            a = a.merge(l, on=["year", "defn"], how="left")
            a["len_lamd"] = a.wd_lamd - a.on_lamd
            if src != "holo":
                a = a[(a.year >= 1951) & ~a.year.isin([1951, 1952, 2100])]
            T[src] = a
        defs = sorted(set(T["holo"].defn))
        for frame, cols in (("dVE", ("on_dVE", "wd_dVE", "len")), ("lam", ("on_lamd", "wd_lamd", "len_lamd"))):
            for var, col in zip(("on", "wd", "len"), cols):
                H = {d: T["holo"][T["holo"].defn == d].set_index("year")[col] for d in defs}
                ref = {d: H[d].loc[REF[0]:REF[1]].mean() for d in defs}
                ok = [d for d in defs if np.isfinite(ref[d]) and H[d].notna().sum() > 1000]
                if len(ok) < 2:
                    continue
                for L, step, ev in CONFIGS:
                    wins = windows(None, L, step, ev)
                    W = np.array([win_means(H[d], wins, L) - ref[d] for d in ok])
                    good = np.isfinite(W).sum(0) >= max(2, int(np.ceil(len(ok) / 2)))
                    hmed = np.nanmedian(W[:, good], axis=0)
                    for scn, src in SCN.items():
                        F = T[src]
                        fut = np.array([F[F.defn == d].set_index("year")[col].loc[2100 - L:2099].mean() - ref[d]
                                        for d in ok])
                        fmed = np.nanmedian(fut)
                        nout = int(sum(np.isfinite(fut[i]) and (fut[i] > np.nanmax(W[i]) or fut[i] < np.nanmin(W[i]))
                                       for i in range(len(ok))))
                        rows.append(dict(region=r, var=var, frame=frame, L=L, step=step, ev82=ev, scn=scn,
                                         ndef=len(ok), n_def_out=nout, **position(hmed, fmed)))
    return pd.DataFrame(rows)


def intensity_tables():
    H = pd.read_csv(ROOT / "tab_coherence/regional_annual_holo.csv"); H = H[H["mask"] == "primary"]
    Fs = {s: pd.read_csv(ROOT / f"tab_coherence/regional_annual_{s}.csv") for s in SCN}
    Fs = {s: f[(f["mask"] == "primary") & (f.year >= 1953) & (f.year <= 2099)] for s, f in Fs.items()}

    def anom(df, r, v, ref):
        s = df[df.region == r].set_index("year")[v].astype(float)
        return 100 * (s - ref) / ref if IVARS[v] == "pct" else s - ref

    A = {}
    for v in IVARS:
        for r in REG:
            ref = H[H.region == r].set_index("year")[v].loc[REF[0]:REF[1]].mean()
            A[("holo", r, v)] = anom(H, r, v, ref)
            for s in SCN:
                A[(s, r, v)] = anom(Fs[s], r, v, ref)
        for hemi, regs in (("NH", NHR), ("SH", SHR)):
            for src in ("holo",) + tuple(SCN):
                A[(src, hemi, v)] = pd.concat([A[(src, r, v)] for r in regs], axis=1).mean(axis=1)
    rows = []
    for v in IVARS:
        for r in REG + ["NH", "SH"]:
            for L, step, ev in CONFIGS:
                wins = windows(None, L, step, ev)
                h = win_means(A[("holo", r, v)], wins, L)
                for s in SCN:
                    f = A[(s, r, v)].loc[2100 - L:2099].mean()
                    rows.append(dict(region=r, var=v, unit="%" if IVARS[v] == "pct" else ("pp" if v == "r95ptot" else "d"),
                                     L=L, step=step, ev82=ev, scn=s, **position(h, f)))
    return pd.DataFrame(rows), A


def direction_table():
    S = pd.read_csv(ROOT / "tab_ens/summary.csv"); S = S[S.set == "P"]
    rows = []
    for r in REG:
        for var in ("on_dVE", "wd_dVE", "len"):
            row = dict(region=r, var=var)
            for per in ("holo", "fut585", "fut245"):
                x = S[(S.region == r) & (S.period == per) & (S["var"] == var)]
                if len(x):
                    x = x.iloc[0]
                    row.update({f"{per}_median": x["median"], f"{per}_q25": x.q25, f"{per}_q75": x.q75,
                                f"{per}_n": x.n, f"{per}_verdict": x.verdict})
            rob = lambda p: row.get(f"{p}_verdict") in ("consensus", "majority")
            row["robust_holo"], row["robust_fut585"], row["robust_fut245"] = rob("holo"), rob("fut585"), rob("fut245")
            row["same_sign_585"] = bool(np.sign(row.get("holo_median", np.nan)) == np.sign(row.get("fut585_median", np.nan)))
            rows.append(row)
    D = pd.DataFrame(rows)
    W = pd.read_csv(ROOT / "tab_ext/windows.csv")
    R = []
    for r in REG:
        row = dict(region=r)
        for per in ("holo", "holo75", "ssp585", "ssp245"):
            x = W[(W.period == per) & (W.region == r)].iloc[0]
            row.update({f"{per}_summer_pr": x.summer_pr, f"{per}_summer_pr_p": x.summer_pr_p})
        R.append(row)
    return D, pd.DataFrame(R)


def excess_table(A):
    per = {"holo": ("holo", 1750, 1850), "holo75": ("holo", 2150, 2250), "ev82": ("holo", *EV82),
           "ssp585": ("ssp585", 2070, 2099), "ssp245": ("ssp245", 2070, 2099)}
    rows = []
    for r in REG:
        for v in ("rx1day", "sdii", "rx5day"):
            x0 = (A[("holo", r, v)] - A[("holo", r, "summer_pr")])
            base = x0.loc[REF[0]:REF[1]].values
            for p, (src, a, b) in per.items():
                x = (A[(src, r, v)] - A[(src, r, "summer_pr")]).loc[a:b].values
                t = sigtest.welch_neff(base, x)
                rows.append(dict(region=r, index=v, period=p, d_index=A[(src, r, v)].loc[a:b].mean(),
                                 d_summer_pr=A[(src, r, "summer_pr")].loc[a:b].mean(),
                                 excess=t["delta"], se=t["se"], p=t["p"]))
    X = pd.DataFrame(rows)
    agg = []
    for (v, p), g in X.groupby(["index", "period"]):
        m, s = g.excess.mean(), g.excess.std(ddof=1)
        from scipy import stats
        h = stats.t.ppf(.975, len(g) - 1) * s / np.sqrt(len(g))
        agg.append(dict(region="mean8", index=v, period=p, excess=m, ci95_lo=m - h, ci95_hi=m + h,
                        n_pos=int((g.excess > 0).sum()), n_sig_pos=int(((g.excess > 0) & (g.p < .05)).sum()),
                        n_sig_neg=int(((g.excess < 0) & (g.p < .05)).sum())))
    return pd.concat([X, pd.DataFrame(agg)], ignore_index=True)


def scaling_table(X):
    th = pd.read_csv(ROOT / "data_unified/forcing_tglob_holo.txt", sep=r"\s+", comment="#", names=["year", "t"]).set_index("year").t
    t0 = th.loc[REF[0]:REF[1]].mean()
    dT = {"holo": th.loc[1750:1850].mean() - t0, "holo75": th.loc[2150:2250].mean() - t0, "ev82": th.loc[EV82[0]:EV82[1]].mean() - t0}
    for s in SCN:
        ts = pd.read_csv(ROOT / f"data_wind_ssp/tglob_eh2pi_{s}.txt", sep=r"\s+", names=["year", "t"]).set_index("year").t
        dT[s] = ts.loc[2070:2099].mean() - t0
    g = X[X["index"] == "rx1day"]
    g = g[g.region != "mean8"].copy(); g["dT"] = g.period.map(dT)
    fut = g[g.period.isin(list(SCN))]
    Amat = np.c_[fut.dT, fut.d_summer_pr]; coef, *_ = np.linalg.lstsq(Amat, fut.d_index, rcond=None)
    g["pred"] = coef[0] * g.dT + coef[1] * g.d_summer_pr
    rows = [dict(period=p, dT=dT[p], a_pct_per_K=coef[0], b=coef[1], r=np.corrcoef(x.d_index, x.pred)[0, 1],
                 rmse=np.sqrt(np.mean((x.d_index - x.pred) ** 2))) for p, x in g.groupby("period")]
    return pd.DataFrame(rows)


def sas_monthly():
    B = pd.read_csv(ROOT / "tab_mech/monthly_budget.csv")
    B = B[(B.region == "SAS") & B.period.isin(["holo", "fut585", "fut245"]) & B.month.between(5, 10)]
    return B[["period", "month", "dP", "dTH", "dDY", "dNL", "dE", "dTE", "P_ref"]]


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    T = timing_tables(); T.to_csv(HERE / "timing_range.csv", index=False, float_format="%.3f")
    I, A = intensity_tables(); I.to_csv(HERE / "intensity_range.csv", index=False, float_format="%.3f")
    D, R = direction_table(); D.to_csv(HERE / "direction.csv", index=False, float_format="%.3f")
    R.to_csv(HERE / "direction_rain.csv", index=False, float_format="%.3f")
    X = excess_table(A); X.to_csv(HERE / "excess.csv", index=False, float_format="%.3f")
    scaling_table(X).to_csv(HERE / "scaling.csv", index=False, float_format="%.3f")
    sas_monthly().to_csv(HERE / "sas_monthly.csv", index=False, float_format="%.3f")
    m = (T.L == 30) & (T.step == 30) & (T.ev82 == "excl")
    print(T[m & (T.frame == "dVE") & (T.scn == "ssp585")].round(1).to_string(index=False))
    print(T[m].groupby(["frame", "scn", "var"]).outside.sum().unstack())
    mi = (I.L == 30) & (I.step == 30) & (I.ev82 == "excl")
    print(I[mi & I.region.isin(REG)].groupby(["scn", "var"]).outside.sum().unstack())
