#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import netCDF4
import cftime
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
for p in ("data_unified", "data_regdef", "lv2024"):
    sys.path.insert(0, str(ROOT / p))
import orbit
from sigtest import welch_neff

POOL = Path(__import__("os").path.expandvars("$ET_CMIP6_ROOT"))
INV = pd.read_csv(HERE / "inventory_pr.csv")
ACT = {"midHolocene": "PMIP", "piControl": "CMIP", "historical": "CMIP", "ssp585": "ScenarioMIP"}
REGS = ["NAM", "NAF", "SAS", "EAS", "SAM", "SAF", "AUS"]
MDAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
TMID = np.concatenate([[0], np.cumsum(MDAYS)[:-1]]) + MDAYS / 2.0
VE_PMIP = 79.5
ORB = {"midHolocene": (0.018682, 180.87), "piControl": (0.016764, 280.33)}
YL = orbit.YL
F_HOLO = 86400.0 / 2.628e6


def pick(model, exp, prefer=None):
    x = INV[(INV.model == model) & (INV.experiment == exp) & (INV.table == "Amon")]
    if x.empty:
        return None
    mems = sorted(x.member.unique())
    for m in ([prefer] if prefer else []) + ["r1i1p1f1"] + mems:
        if m in mems:
            return x[x.member == m].iloc[0]


def files(r, exp):
    d = POOL / ACT[exp] / r.institution / r.model / exp / r.member / "Amon" / "pr" / r.grid / r.version
    return sorted(d.glob("*.nc"))


def _times(f):
    with netCDF4.Dataset(f) as ds:
        t = ds["time"]; bn = getattr(t, "bounds", None)
        tv = ds[bn][:].mean(1) if bn and bn in ds.variables else t[:]
        dd = cftime.num2date(np.asarray(tv), t.units, calendar=getattr(t, "calendar", "standard"),
                             only_use_cftime_datetimes=True)
    return np.array([d.year for d in dd]), np.array([d.month for d in dd])


def read_monthly(fs, years=None, last=None):
    T = [(f,) + _times(f) for f in fs]
    allm = {}
    for _, yy, mm in T:
        for y, m in zip(yy, mm):
            allm.setdefault(int(y), set()).add(int(m))
    full = sorted(y for y, ms in allm.items() if len(ms) == 12 and (years is None or y in years))
    if last:
        full = full[-last:]
    keep = set(full)
    out, parts = {}, {}
    for f, yy, mm in T:
        with netCDF4.Dataset(f) as ds:
            lat = ds["lat"][:].astype("f8"); lon = ds["lon"][:].astype("f8") % 360
            rows = np.where((lat >= -40) & (lat <= 45))[0]
            sel = np.where(np.isin(yy, list(keep)))[0]
            if len(sel) == 0:
                continue
            ds.set_auto_maskandscale(False)
            a = ds["pr"][sel[0]:sel[-1] + 1, rows[0]:rows[-1] + 1, :][sel - sel[0]].astype("f4")
        a[a > 1e10] = np.nan
        a *= 86400.0
        for i, k in enumerate(sel):
            parts.setdefault(int(yy[k]), {})[int(mm[k])] = a[i]
    for y in full:
        out[y] = np.stack([parts[y][m] for m in range(1, 13)])
    return lat[rows], lon, out


def land_frac(model, lat, lon):
    src = {"NESM3": "MPI-ESM1-2-LR", "FGOALS-f3-L": "CESM2"}.get(model, model)
    for exp in ("historical", "piControl", "midHolocene"):
        fs = sorted((POOL / ACT[exp]).glob(f"*/{src}/{exp}/*/fx/sftlf/*/*/*.nc"))
        if fs:
            break
    with netCDF4.Dataset(fs[0]) as ds:
        la = ds["lat"][:].astype("f8"); lo = ds["lon"][:].astype("f8") % 360
        s = np.ma.getdata(ds["sftlf"][:]).astype("f8")
    s = s * (100.0 if s.max() <= 1.0 else 1.0)
    i = np.abs(la[:, None] - lat[None, :]).argmin(0)
    j = np.abs(((lo[:, None] - lon[None, :]) + 180) % 360 - 180).argmin(0)
    return s[np.ix_(i, j)] > 50.0, src


def domain(clim, lat, lon, land):
    sh = (lat < 0)[:, None]
    mj = np.einsum("m,myx->yx", np.where(np.isin(np.arange(12), [4, 5, 6, 7, 8]), MDAYS, 0), clim)
    nd = np.einsum("m,myx->yx", np.where(np.isin(np.arange(12), [10, 11, 0, 1, 2]), MDAYS, 0), clim)
    tot = np.einsum("m,myx->yx", MDAYS, clim)
    summer = np.where(sh, nd, mj); winter = np.where(sh, mj, nd)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = summer / tot
    lat2 = lat[:, None] + 0 * lon[None, :]
    return (summer - winter > 300.0) & (frac > 0.55) & land & (lat2 >= -40) & (lat2 <= 45)


def regions(dom, lat, lon):
    la = lat[:, None] + 0 * lon[None, :]; lo = 0 * lat[:, None] + lon[None, :]
    nh, sh = la > 0, la < 0
    amer = (lo >= 180) & (lo < 330); afr = (lo >= 330) | (lo < 60); asia = (lo >= 60) & (lo < 180)
    eas = asia & (lo >= 100) & (la >= 20)
    m = {"NAM": nh & amer, "NAF": nh & afr, "SAS": nh & asia & ~eas, "EAS": nh & eas,
         "SAM": sh & amer, "SAF": sh & afr, "AUS": sh & asia}
    w = np.cos(np.deg2rad(la))
    return {k: (v & dom) * w for k, v in m.items()}


def series(data, W):
    ys = sorted(data)
    out = np.full((len(ys), 12, len(REGS)), np.nan)
    for i, y in enumerate(ys):
        a = np.nan_to_num(data[y])
        for j, r in enumerate(REGS):
            if W[r].sum() > 0:
                out[i, :, j] = np.einsum("myx,yx->m", a, W[r]) / W[r].sum()
    return np.array(ys), out


def harm(x):
    w = 2 * np.pi * TMID / 365.0
    A = np.column_stack([np.ones(12), np.cos(w), np.sin(w)])
    c = np.linalg.lstsq(A, np.moveaxis(x, -1, 0).reshape(12, -1), rcond=None)[0].reshape((3,) + x.shape[:-1])
    return (np.arctan2(c[2], c[1]) * 365.0 / (2 * np.pi)) % 365.0


def wrap(d):
    return (d + YL / 2) % YL - YL / 2


def lamd(t_after_ve, e, lp):
    t = t_after_ve % YL
    lam = brentq(lambda L: orbit.t_after_ve(L, e, lp) - t, 0.0, 360 - 1e-9)
    return lam * YL / 360.0


def orb(exp, years=None):
    if exp in ORB:
        return ORB[exp]
    e, lp = zip(*[orbit.orbit_params(int(y), True) for y in years])
    return float(np.mean(e)), float(np.mean(lp))


def phase_stats(ys, X, ve):
    pk = harm(X.mean(0).T)
    ypk = harm(np.moveaxis(X, 1, 2))
    ypk = pk[None] + wrap(ypk - pk[None])
    return pk - ve, ypk - ve


def yrs(ys):
    ys = np.asarray(ys); br = np.where(np.diff(ys) > 1)[0]
    a = np.r_[ys[0], ys[br + 1]]; b = np.r_[ys[br], ys[-1]]
    return "+".join(f"{x}-{y}" for x, y in zip(a, b))


def compare(rows, model, label, ref, test, orbA, orbB):
    (ysA, XA, veA), (ysB, XB, veB) = ref, test
    pA, yA = phase_stats(ysA, XA, veA)
    pB, yB = phase_stats(ysB, XB, veB)
    for j, r in enumerate(REGS):
        if not np.isfinite(pA[j]) or not np.isfinite(pB[j]):
            continue
        d = wrap(pB[j] - pA[j])
        t = welch_neff(yA[:, j], yB[:, j])
        la = lamd(pB[j], *orbB) - lamd(pA[j], *orbA)
        rows.append(dict(model=model, period=label, region=r, phase_ref=pA[j], phase=pB[j], d_dVE=d,
                         d_lamd=wrap(la), p=t["p"], n_ref=len(ysA), n=len(ysB), years_ref=yrs(ysA), years=yrs(ysB)))


def run_cmip(model, rows, cells):
    mh = pick(model, "midHolocene"); pi = pick(model, "piControl", mh.member if mh is not None else None)
    lat, lon, P = read_monthly(files(pi, "piControl"), last=100)
    land, lsrc = land_frac(model, lat, lon)
    clim = np.nanmean(np.stack([P[y] for y in P]), 0)
    dom = domain(clim, lat, lon, land)
    W = regions(dom, lat, lon)
    for r in REGS:
        cells.append(dict(model=model, region=r, cells=int((W[r] > 0).sum()), land_from=lsrc, pi_member=pi.member))
    ysP, XP = series(P, W); del P
    ref = (ysP, XP, VE_PMIP)
    if mh is not None:
        _, _, M = read_monthly(files(mh, "midHolocene"), last=100)
        ys, X = series(M, W)
        compare(rows, model, "mh", ref, (ys, X, VE_PMIP), ORB["piControl"], ORB["midHolocene"])
    hs = INV[(INV.model == model) & (INV.table == "Amon")]
    both = sorted(set(hs[hs.experiment == "historical"].member) & set(hs[hs.experiment == "ssp585"].member))
    if both:
        mem = next((m for m in [pi.member, "r1i1p1f1"] if m in both), both[0])
        h = pick(model, "historical", mem); s = pick(model, "ssp585", mem)
        _, _, H = read_monthly(files(h, "historical"), set(range(1851, 1901)))
        _, _, F = read_monthly(files(s, "ssp585"), set(range(2070, 2100)))
        yh, XH = series(H, W); yf, XF = series(F, W)
        fut = (yf, XF, VE_PMIP)
        compare(rows, model, "ssp585", ref, fut, ORB["piControl"], orb("ssp585", yf))
        compare(rows, model, "ssp585_vs_hist", (yh, XH, VE_PMIP), fut, orb("historical", yh), orb("ssp585", yf))
        cells.append(dict(model=model, region="_members", cells=0, land_from=lsrc, pi_member=f"hist/ssp {mem}"))
    print(model, "done", flush=True)


def run_ours(rows, cells):
    import unified as U
    Z = np.load(ROOT / "lv2024/series.npz")
    regs9 = list(Z["regs"])
    jj = [regs9.index(r) for r in REGS]
    mask = Z["mask_ka0"]
    W = np.stack([U.W2D * mask[regs9.index(r)] for r in REGS], -1)
    WN = W / W.sum((0, 1))
    win = {"ka80": (1750, 1850), "ka60": (3750, 3850), "ka0": (9701, 9800)}
    S = {}
    M = U.HoloMonthly(F_HOLO)
    WF = WN.reshape(-1, len(REGS)); nz = WF.any(1)
    for k, (a, b) in win.items():
        ys = list(range(a, b + 1))
        i0 = (a - 1500 - (1 if a > 1502 else 0)) * 12
        tt = M.ym[[i0, i0 + 12 * len(ys) - 1]]
        assert tt[0] == a * 100 + 1 and tt[1] == b * 100 + 12, tt
        X = M.read(i0, i0 + 12 * len(ys))
        X = X.reshape(len(ys), 12, -1)[:, :, nz] @ WF[nz]
        ve = np.mean([orbit.ve(y, False) for y in ys])
        S[k] = (np.array(ys), X, ve)
    sel = (Z["holo_years"] >= 9701)
    d0 = np.nanmax(np.abs(S["ka0"][1] - Z["holo_ka0_mon"][sel][:, :, jj]))
    print("monthly vs daily-based 0 ka regional months, max abs diff (mm/day):", round(float(d0), 4), flush=True)

    def o(ys):
        e, lp = zip(*[orbit.orbit_params(int(y), False) for y in ys])
        return float(np.mean(e)), float(np.mean(lp))
    for lab, k in (("ours_8ka", "ka80"), ("ours_6ka", "ka60")):
        compare(rows, "AWIESM2 (this study)", lab, S["ka0"], S[k], o(S["ka0"][0]), o(S[k][0]))
    ys = Z["ssp585_years"]; sel = (ys >= 2070) & (ys <= 2099)
    fut = (ys[sel], Z["ssp585_ka0_mon"][sel][:, :, jj], float(Z["ssp585_ve"][sel].mean()))
    compare(rows, "AWIESM2 (this study)", "ours_ssp585", S["ka0"], fut, o(S["ka0"][0]),
            tuple(np.mean([orbit.orbit_params(int(y), True) for y in ys[sel]], 0)))
    for j, r in enumerate(REGS):
        cells.append(dict(model="AWIESM2 (this study)", region=r, cells=int(mask[regs9.index(r)].sum()), land_from="slm_t63",
                          pi_member="0 ka"))


if __name__ == "__main__":
    rows, cells = [], []
    run_ours(rows, cells)
    models = sorted(INV[(INV.experiment == "midHolocene") & (INV.table == "Amon")].model.unique()) + ["AWI-ESM-1-REcoM"]
    for m in models:
        try:
            run_cmip(m, rows, cells)
        except Exception as e:
            print("FAILED", m, repr(e), flush=True)
    pd.DataFrame(rows).to_csv(HERE / "lv_mm.csv", index=False, float_format="%.3f")
    pd.DataFrame(cells).to_csv(HERE / "lv_mm_cells.csv", index=False)
    print("ALL DONE")
