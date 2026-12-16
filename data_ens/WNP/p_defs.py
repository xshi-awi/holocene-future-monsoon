#!/usr/bin/env python3
import sys
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wnpcore as W
from wnpcore import enslib, C, WW, WWH, R3, KU_LAYOUT

ROOT = W.ROOT
rng = np.random.default_rng(20261115)
w = C["w"]
KU_IDX, KU_SHAPE, KU_INNER = KU_LAYOUT
KU_W = w[KU_IDX][KU_INNER]
KU_WN = np.where(np.isin(np.arange(len(KU_IDX)), KU_INNER), w[KU_IDX], 0.0)
iWW = np.where(WW)[0]; iR3 = np.where(R3)[0]
B17C = C["b17ok"][iWW].astype(bool)
log = []


def read(src):
    years, g, _ = enslib.load("WNP", src)
    ny = len(years)
    D = np.empty((ny, 365, len(iWW)), "f4")
    PH = np.empty((ny, 73, len(KU_IDX))); PR3 = np.empty((ny, 73, len(iR3)))
    for i0 in range(0, ny, 500):
        blk = np.asarray(g[i0:i0 + 500], "f4")
        D[i0:i0 + 500] = blk[:, :, iWW]
        PH[i0:i0 + 500] = W.pentads(blk[:, :, KU_IDX]); PR3[i0:i0 + 500] = W.pentads(blk[:, :, iR3])
    return years, D, PH, PR3


def a2a1_ka0(D, years):
    sel = (years >= 9701) & (years <= 9800)
    cl = np.nanmean(D[sel].astype("f8"), 0)
    f = np.fft.rfft(cl, axis=0)
    return np.abs(f[2]) / np.abs(f[1])


def run(src, skip_dun):
    years, D, PH, PR3 = read(src)
    print(src, "read", D.shape, flush=True)
    out = {}
    wW = w[iWW]
    F = D.astype("f8") @ (wW / wW.sum())
    pbar = enslib.moving(F.mean(1), years, src)
    out["LM01_WW"] = W.cumanom(F, pbar)
    out["SA14_WW"] = W.fracacc(F)
    S = W.daily_clim_stats(D, years, src)
    on, wd = W.dunning(D, S, skip_dun)
    out["DUN16_WW"] = (W.wmedian_rows(on, wW), W.wmedian_rows(wd, wW))
    on, wd = W.b17core(D[:, :, B17C], {k: v[:, B17C] for k, v in S.items()})
    out["B17_WW"] = (W.wmedian_rows(on, wW[B17C]), W.wmedian_rows(wd, wW[B17C]))
    print(src, "yearly done", flush=True)
    PWW = PH[:, :, KU_INNER]
    out["regdef_recomputed"] = W.clim_yearly(W.wl02_cells, PWW, years, src, KU_W)
    out["KU06_WW"] = W.clim_yearly(W.ku06_cells, PH, years, src, KU_W)
    out["R3_recomputed"] = W.clim_yearly(W.wl02_cells, PR3, years, src, w[iR3])
    print(src, "clim done", flush=True)
    kinds = {"KU06_WW": "clim", "regdef_recomputed": "clim", "R3_recomputed": "clim"}
    df = pd.concat([enslib.annual_frame("WNP", src, k, years, *v, kind=kinds.get(k, "yearly"))
                    for k, v in out.items()], ignore_index=True)
    keep = np.zeros(len(years), bool)
    for wa, sa, wb, sb in W.PERIODS_ALL.values():
        for nm, s in ((wa, sa), (wb, sb)):
            if s == src:
                keep |= np.isin(years, W.window_years(nm))
    win = dict(years=years[keep], PH=PH[keep], PR3=PR3[keep])
    return df, win


if __name__ == "__main__":
    yh, Dh, _, _ = read("holo")
    a21 = a2a1_ka0(Dh, yh); skip = a21 > 1.0
    del Dh
    log.append(f"Dunning: WW cells with A2/A1(0 ka) > 1 skipped: {int(skip.sum())} of {len(skip)}")
    log.append(f"B17: WW cells with b17ok: {int(B17C.sum())} of {len(B17C)}; R3 cells: {len(iR3)}")
    wins = {}
    for src in enslib.SRCS:
        df, wins[src] = run(src, skip)
        df.to_csv(HERE / f"p_annual_{src}.csv", index=False, float_format="%.3f")
    rows = []
    data_ku = {s: (wins[s]["PH"], wins[s]["years"]) for s in wins}
    data_ww = {s: (wins[s]["PH"][:, :, KU_INNER], wins[s]["years"]) for s in wins}
    data_r3 = {s: (wins[s]["PR3"], wins[s]["years"]) for s in wins}
    tests = (("exist_regdef", W.wl02_cells, data_ww, KU_W, KU_W), ("KU06_WW", W.ku06_cells, data_ku, KU_W, KU_WN),
             ("exist_R3_sens", W.wl02_cells, data_r3, w[iR3], w[iR3]))
    first = {k: v for k, v in W.PERIODS_ALL.items() if k != "holo"}
    later = {"holo": W.PERIODS_ALL["holo"]}
    caches = {t[0]: {} for t in tests}
    for per in (first, later):
        for name, fn, dat, ww_, wn_ in tests:
            rows += W.clim_deltas(name, fn, dat, ww_, wn_, rng, periods=per, cache=caches[name])
    order = {k: i for i, k in enumerate(W.PERIODS_ALL)}
    rows.sort(key=lambda r: ([t[0] for t in tests].index(r["defn"]), order[r["period"]]))
    pd.DataFrame(rows).to_csv(HERE / "p_clim_deltas.csv", index=False, float_format="%.4f")
    (HERE / "p_check.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
