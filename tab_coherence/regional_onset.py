#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_unified"))
from unified import REGIONS, NH_REG, SH_REG, region_box, W2D, REF, wmedian
from sigtest import welch_neff

DU = ROOT / "data_unified"
MASKS = ["primary", "persistent", "core"]
SH = set(SH_REG)
rng = np.random.default_rng(20261114)


def load(src):
    d = DU / src
    reg = {}
    years = []
    for f in sorted(d.glob("regional_*.npz")):
        z = np.load(f)
        years.append(z["years"])
        for k in z.files:
            if k not in ("years",):
                reg.setdefault(k, []).append(z[k])
    years = np.concatenate(years)
    reg = {k: np.concatenate(v) for k, v in reg.items()}
    rows = pd.concat([pd.read_csv(f) for f in sorted(d.glob("rows_*.csv"))], ignore_index=True)
    return years, reg, rows


def frames(series, years, sh):
    if not sh:
        return series.copy()
    nxt = np.vstack([series[1:], np.full((1, 365), np.nan)])
    ok = np.append(np.diff(years) == 1, False)
    out = np.hstack([series[:, 181:], nxt[:, :181]])
    out[~ok] = np.nan
    return out


def moving_mean(ann, years, W, excl):
    use = np.isfinite(ann) & ~np.isin(years, list(excl))
    out = np.full(len(ann), np.nan)
    cs = np.concatenate([[0], np.cumsum(np.where(use, ann, 0))])
    cn = np.concatenate([[0], np.cumsum(use)])
    for i, y in enumerate(years):
        a = np.searchsorted(years, y - W); b = np.searchsorted(years, y + W, side="right")
        n = cn[b] - cn[a]
        out[i] = (cs[b] - cs[a]) / n if n else np.nan
    return out


def regional_defs(years, reg, rows, W, excl):
    out = []
    for m in MASKS:
        for r in REGIONS:
            key = f"{m}_{r}"
            if key not in reg or np.isnan(reg[key]).all():
                continue
            sh = r in SH
            fr = frames(reg[key], years, sh)
            ann = reg[key].mean(1)
            pbar = moving_mean(ann, years, W, excl)
            ok = np.isfinite(fr).all(1) & np.isfinite(pbar)
            C = np.cumsum(fr - pbar[:, None], 1)
            on = np.argmin(C[:, :274], 1) + 1
            wd = np.array([o + np.argmax(c[o:]) for o, c in zip(on, C)])
            cum = np.cumsum(fr, 1); tot = cum[:, -1:]
            f_on = (cum >= 0.2 * tot).argmax(1); f_wd = (cum >= 0.8 * tot).argmax(1)
            summer = np.nanmean(fr[:, 123:274], 1) if sh else np.nanmean(fr[:, 120:273], 1)
            df = pd.DataFrame(dict(year=years, mask=m, region=r,
                                   R1on=np.where(ok, on, np.nan), R1wd=np.where(ok, wd, np.nan),
                                   R2on=np.where(ok, f_on, np.nan), R2wd=np.where(ok, f_wd, np.nan),
                                   summer_pr=np.where(np.isfinite(fr).all(1), summer, np.nan),
                                   annual_pr=ann))
            out.append(df)
    df = pd.concat(out, ignore_index=True)
    rr = rows.rename(columns={"zwon": "R3on", "zwwd": "R3wd", "b17on": "R4on", "b17wd": "R4wd"})
    keep = ["year", "mask", "region", "R3on", "R3wd", "R4on", "R4wd", "rx1day", "rx5day", "prcptot",
            "sdii", "r95ptot", "r95ptot_6190", "p99freq", "cdd", "fron", "frwd"]
    df = df.merge(rr[keep], on=["year", "mask", "region"], how="left")
    for d in "1234":
        df[f"R{d}len"] = df[f"R{d}wd"] - df[f"R{d}on"]
    return df


def sig_test(a, b):
    t = welch_neff(a, b)
    return t["delta"], t["p"]


def main():
    yh, regh, rowh = load("out_holo")
    holo = regional_defs(yh, regh, rowh, 50, set())
    holo["src"] = "holo"
    futs = {}
    for s in ("ssp245", "ssp585"):
        yf, regf, rowf = load(f"out_fut_{s}")
        f = regional_defs(yf, regf, rowf, 15, {1951, 1952, 2100})
        f["src"] = s
        futs[s] = f
    HERE.mkdir(exist_ok=True)
    holo.to_csv(HERE / "regional_annual_holo.csv", index=False, float_format="%.4g")
    for s, f in futs.items():
        f.to_csv(HERE / f"regional_annual_{s}.csv", index=False, float_format="%.4g")

    rf = np.load(DU / "ref" / "ref_fields.npz"); mk = np.load(DU / "ref" / "masks.npz")
    r3 = {}
    for key in REF:
        for m in MASKS:
            for r in REGIONS:
                c = region_box(r) & mk[m] & mk["b17ok"]
                if c.any():
                    r3[(key, m, r)] = (wmedian(rf[f"zwon_{key}"][c], W2D[c]),
                                       wmedian(rf[f"zwwd_{key}"][c], W2D[c]))

    def win(df, key):
        _, y0, y1 = REF[key]
        return df[(df.year >= y0) & (df.year <= y1)].sort_values("year")
    periods = {"holocene": (holo, "ka75", holo, "ka0"),
               "hist": (holo, "ka0", futs["ssp585"], "recent"),
               "ssp585": (holo, "ka0", futs["ssp585"], "fut585"),
               "ssp245": (holo, "ka0", futs["ssp245"], "fut245")}
    timing = ["on", "wd", "len"]
    amounts = ["summer_pr", "rx1day", "rx5day", "sdii", "prcptot", "r95ptot", "p99freq", "cdd"]
    drows = []
    for per, (da, ka, db, kb) in periods.items():
        A, B = win(da, ka), win(db, kb)
        for m in MASKS:
            for r in REGIONS:
                a = A[(A["mask"] == m) & (A.region == r)]; b = B[(B["mask"] == m) & (B.region == r)]
                if a.empty or b.empty:
                    continue
                row = dict(period=per, mask=m, region=r, hemi="SH" if r in SH else "NH")
                for t in timing:
                    for d in "1234":
                        col = f"R{d}{t}"
                        if d == "3" and (ka, m, r) in r3 and (kb, m, r) in r3:
                            xa, xb = r3[(ka, m, r)], r3[(kb, m, r)]
                            va = {"on": xa[0], "wd": xa[1], "len": xa[1] - xa[0]}[t]
                            vb = {"on": xb[0], "wd": xb[1], "len": xb[1] - xb[0]}[t]
                            row[col] = vb - va; row[col + "_p"] = np.nan
                        else:
                            row[col], row[col + "_p"] = sig_test(a[col].values, b[col].values)
                for v in amounts:
                    obs, p = sig_test(a[v].values, b[v].values)
                    base = np.nanmean((b if per == "holocene" else a)[v].values)
                    row[v] = obs if v in ("cdd", "p99freq", "r95ptot") else 100 * obs / base
                    row[v + "_p"] = p
                drows.append(row)
    D = pd.DataFrame(drows)
    hc = [c for c in D.columns if c not in ("period", "mask", "region", "hemi") and not c.endswith("_p")]
    D.loc[D.period == "holocene", hc] = 0.0 - D.loc[D.period == "holocene", hc]
    D.to_csv(HERE / "deltas.csv", index=False, float_format="%.4g")

    crow = []
    for (per, m), g in D.groupby(["period", "mask"]):
        for hemi, regs in (("NH", NH_REG), ("SH", SH_REG)):
            h = g[g.region.isin(regs)].set_index("region")
            for t in timing:
                s1 = np.sign(h[f"R1{t}"])
                c1 = (s1 != 0).all() and s1.nunique() == 1
                sig = (h[f"R1{t}_p"] < 0.05) & (np.sign(h[f"R1{t}"]) == s1.iloc[0])
                c2 = sig.sum() >= int(np.ceil(2 * len(regs) / 3))
                agree = {rg: int(sum(np.sign(h.loc[rg, f"R{d}{t}"]) == s1[rg] for d in "1234")) for rg in h.index}
                c3 = all(v >= 3 for v in agree.values())
                verdict = "coherent" if c1 and c2 and c3 else ("weak" if c1 and c2 else "no")
                crow.append(dict(period=per, mask=m, hemi=hemi, metric=t, verdict=verdict, C1=c1, C2=c2, C3=c3,
                                 signs=" ".join(f"{rg}{'+' if s1[rg] > 0 else '-' if s1[rg] < 0 else '0'}"
                                                f"{'*' if sig[rg] else ''}({agree[rg]}/4)" for rg in h.index)))
            for v in amounts:
                s1 = np.sign(h[v]); c1 = (s1 != 0).all() and s1.nunique() == 1
                sig = (h[v + "_p"] < 0.05) & (s1 == s1.iloc[0])
                c2 = sig.sum() >= int(np.ceil(2 * len(regs) / 3))
                verdict = "coherent" if c1 and c2 else ("weak" if c1 else "no")
                crow.append(dict(period=per, mask=m, hemi=hemi, metric=v, verdict=verdict, C1=c1, C2=c2, C3=np.nan,
                                 signs=" ".join(f"{rg}{'+' if s1[rg] > 0 else '-' if s1[rg] < 0 else '0'}"
                                                f"{'*' if sig[rg] else ''}" for rg in h.index)))
    C = pd.DataFrame(crow)
    C.to_csv(HERE / "coherence.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(C[C["mask"] == "primary"].to_string(index=False))


if __name__ == "__main__":
    main()
