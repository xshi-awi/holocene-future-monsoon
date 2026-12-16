#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
FM = HERE.parent / "data_unified/forcing_monthly"
SEAS_N = {"May": [5], "Jun": [6], "MJ": [5, 6], "MJJ": [5, 6, 7], "JJA": [6, 7, 8]}
SEAS_S = {"Sep": [9], "Oct": [10], "Nov": [11], "SON": [9, 10, 11], "ON": [10, 11], "OND": [10, 11, 12]}
WIN = {"ka8": ("holo", 1750, 1850), "ka0": ("holo", 9701, 9800),
       "ssp585": ("ssp585", 2070, 2099), "ssp245": ("ssp245", 2070, 2099)}


def monthly(var, exp):
    return pd.read_csv(FM / f"{var}_{exp}.txt", sep=r"\s+", comment="#", names=["year", "month", "v"])


def seasonal(var, exp, months):
    m = monthly(var, exp)
    m = m[m.month.isin(months)]
    g = m.groupby("year").v
    s = g.mean()[g.count() == len(months)]
    return s


def window_mean(var, months, key):
    exp, a, b = WIN[key]
    s = seasonal(var, exp, months)
    return s.loc[a:b].mean()


rows = []
for hemi, seas, tvars, ivar in (("NH", SEAS_N, ("t2m_nhland", "t2m_nhall"), "ins_n1030"),
                                ("SH", SEAS_S, ("t2m_shland", "t2m_shall"), "ins_s1030")):
    for sn, ms in seas.items():
        for var in tvars + (ivar,):
            ref = window_mean(var, ms, "ka0")
            row = dict(hemisphere=hemi, season=sn, var=var, ka0=ref)
            for k in ("ka8", "ssp585", "ssp245"):
                row[f"d_{k}"] = window_mean(var, ms, k) - ref
            rows.append(row)
T = pd.DataFrame(rows)
T.to_csv(HERE / "onset_temp_table.csv", index=False, float_format="%.3f")
print(T.pivot_table(index=["hemisphere", "season"], columns="var", values="d_ka8", sort=False).round(2).to_string())
print(T.pivot_table(index=["hemisphere", "season"], columns="var", values="d_ssp585", sort=False).round(2).to_string())
print(T.pivot_table(index=["hemisphere", "season"], columns="var", values="d_ssp245", sort=False).round(2).to_string())
