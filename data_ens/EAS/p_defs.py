#!/usr/bin/env python3
import sys, pickle
import numpy as np, pandas as pd
import eas_lib as L
E = L.E

SEED = {"exist_regdef": 11, "KU06": 12, "KU06jp_sens": 13, "Kong17": 14, "Kong17pre_sens": 15, "exist_R3_sens": 16}


def som_stages(Xd, M, rank):
    out = []
    for i0 in range(0, Xd.shape[0], 200):
        out.append(rank[L.som_assign(Xd[i0:i0 + 200], M)])
    return np.concatenate(out)


def kong_fn(M, rank, stage_on):
    def fn(Dc):
        return L.kong_dates(som_stages(L.kong_prep(Dc), M, rank), stage_on=stage_on)
    return fn


def run(src):
    out = L.HERE
    years, P5 = L.read_cells(src, kind="pent")
    _, Dk = L.read_cells(src, L.DOM["kong"], kind="day")
    _, Dr = L.read_cells(src, L.DOM["regdef"], kind="day")
    print(src, "read", P5.shape, Dk.shape, flush=True)

    fsom = out / "kong_som.npz"
    if src == "holo":
        k0 = L.window_years("ka0", years)
        X0 = L.kong_prep(Dk[k0].astype("f8").mean(0))
        M = L.train_som(X0)
        lab = L.som_assign(X0, M)
        order = np.argsort([np.mean(np.where(lab == k)[0]) if (lab == k).any() else 999 for k in range(5)])
        rank = np.empty(5, int); rank[order] = np.arange(1, 6)
        np.savez(fsom, M=M, rank=rank, stages0=rank[lab])
    z = np.load(fsom); M, rank = z["M"], z["rank"]

    Pc = L.moving_cells(P5, years, src)
    Dkc = L.moving_cells(Dk, years, src)
    print(src, "moving climatologies done", flush=True)
    res = {}
    res["exist_regdef"] = L.wl02(Pc, L.DOM["regdef"])
    res["KU06"] = L.ku06(Pc, L.DOM["regdef"])
    res["KU06jp_sens"] = L.ku06(Pc, L.DOM["japan"], area=True)
    st = som_stages(L.kong_prep(Dkc), M, rank)
    res["Kong17"] = L.kong_dates(st, 3)
    res["Kong17pre_sens"] = L.kong_dates(st, 2)
    res["exist_R3_sens_check"] = L.wl02(Pc, L.DOM["r3"])
    bad = ~np.isfinite(P5).all((1, 2))
    rows = []
    for d, (on, wd) in res.items():
        on = np.where(bad, np.nan, on); wd = np.where(bad, np.nan, wd)
        if d == "exist_R3_sens_check":
            np.save(out / f"r3check_{src}.npy", np.stack([on, wd])); continue
        rows.append(E.annual_frame(L.REG, src, d, years, on, wd, kind="clim"))

    sty = np.concatenate([som_stages(L.kong_prep(Dk[i0:i0 + 500]), M, rank) for i0 in range(0, len(Dk), 500)])
    on, wd = L.kong_dates(sty, 3)
    rows.append(E.annual_frame(L.REG, src, "Kong17yr_sens", years, np.where(bad, np.nan, on), np.where(bad, np.nan, wd)))

    w = L.W[L.DOM["regdef"]]; w = w / w.sum()
    S = Dr.astype("f8") @ w
    pbar = E.moving(S.mean(1), years, src)
    ok = np.isfinite(S).all(1) & np.isfinite(pbar)
    Cm = np.cumsum(S - pbar[:, None], 1)
    on = np.argmin(np.where(np.isfinite(Cm), Cm, np.inf)[:, :274], 1) + 1
    wd = np.array([o + np.nanargmax(c[o:]) if np.isfinite(c).all() else 0 for o, c in zip(on, Cm)])
    rows.append(E.annual_frame(L.REG, src, "LM01_land_sens", years, np.where(ok, on, np.nan), np.where(ok, wd, np.nan)))
    cum = np.cumsum(S, 1); tot = cum[:, -1:]
    f_on = (cum >= 0.2 * tot).argmax(1); f_wd = (cum >= 0.8 * tot).argmax(1)
    okf = np.isfinite(S).all(1)
    rows.append(E.annual_frame(L.REG, src, "SA14_land_sens", years, np.where(okf, f_on, np.nan), np.where(okf, f_wd, np.nan)))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / f"p_{src}.csv", index=False, float_format="%.3f")
    print(df.groupby("defn")[["on_cal", "wd_cal", "on_dVE", "wd_dVE", "len"]].mean().round(1).to_string(), flush=True)

    window_step(src, years, P5, Dk, M, rank)


def window_step(src, years, P5, Dk, M, rank):
    out = L.HERE
    wins = L.clim_windows(src)
    w = L.W[L.DOM["regdef"]]; w = w / w.sum()
    infl_reg = (P5[:, 24:55, :][:, :, L.DOM["regdef"]].astype("f8") @ w).mean(1)
    wr3 = L.W[L.DOM["r3"]] / L.W[L.DOM["r3"]].sum()
    infl_r3 = (P5[:, 24:55, :][:, :, L.DOM["r3"]].astype("f8") @ wr3).mean(1)
    wk = L.W[L.DOM["kong"]] / L.W[L.DOM["kong"]].sum()
    infl_k = (Dk[:, L.MJJAS, :].astype("f8") @ wk).mean(1)
    fns = {"exist_regdef": (lambda X: L.wl02(X, L.DOM["regdef"]), "P5", infl_reg),
           "KU06": (lambda X: L.ku06(X, L.DOM["regdef"]), "P5", infl_reg),
           "KU06jp_sens": (lambda X: L.ku06(X, L.DOM["japan"], area=True), "P5", infl_reg),
           "exist_R3_sens": (lambda X: L.wl02(X, L.DOM["r3"]), "P5", infl_r3),
           "Kong17": (kong_fn(M, rank, 3), "Dk", infl_k),
           "Kong17pre_sens": (kong_fn(M, rank, 2), "Dk", infl_k)}
    winres = {}
    for wn in wins:
        sel = L.window_years(wn, years)
        if src != "holo":
            sel &= ~np.isin(years, E.EXCL_FUT)
        for d, (fn, arr, infl) in fns.items():
            X = (P5 if arr == "P5" else Dk)[sel]
            rng = np.random.default_rng(1000 * SEED[d] + sum(map(ord, wn)))
            winres[(d, wn)] = L.clim_window(X, years[sel], src, fn, infl[sel], rng)
            print(src, wn, d, {v: round(float(winres[(d, wn)][v]["dVE"]), 1) for v in ("on", "wd", "len")},
                  "n_eff", round(winres[(d, wn)]["n_eff"], 1), flush=True)
    with open(out / f"pwin_{src}.pkl", "wb") as f:
        pickle.dump(winres, f)


def run_wins(src):
    yall = np.load(L.ENS / f"years_{src}.npy")
    ysel = np.zeros(len(yall), bool)
    for wn in L.clim_windows(src):
        ysel |= L.window_years(wn, yall)
    years, P5 = L.read_cells(src, kind="pent", ysel=ysel)
    _, Dk = L.read_cells(src, L.DOM["kong"], kind="day", ysel=ysel)
    print(src, "window years read", P5.shape, Dk.shape, flush=True)
    z = np.load(L.HERE / "kong_som.npz")
    window_step(src, years, P5, Dk, z["M"], z["rank"])


if __name__ == "__main__":
    if sys.argv[1] == "--wins":
        for s in sys.argv[2:]:
            run_wins(s)
    else:
        for s in sys.argv[1:]:
            run(s)
