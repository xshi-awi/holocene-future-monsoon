#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper/npj/supp_data"; OUT.mkdir(parents=True, exist_ok=True)
REG = {"SAS": "South Asia", "EAS": "East Asia", "WNP": "western North Pacific", "NAF": "North Africa",
       "NAM": "North America", "SAM": "South America", "SAF": "southern Africa", "AUS": "Australia"}
PER = {"holo": "8 ka minus 0 ka", "holo75": "7.5 ka minus 0 ka", "fut585": "2070-2099 SSP5-8.5 minus 0 ka",
       "fut245": "2070-2099 SSP2-4.5 minus 0 ka"}
VAR = {"on_dVE": "onset", "wd_dVE": "withdrawal", "len": "rainy-season length"}
PFMT = lambda p: "<0.0001" if p < 0.0001 else f"{p:.4f}"

m = pd.read_csv(ROOT / "tab_ens/members.csv")
names = pd.read_csv(ROOT / "fig_si/defnames.csv").rename(columns={"code": "defn"})
m = m[m.period.isin(PER) & (m.family == "P")].merge(names[["region", "defn", "name", "role"]], on=["region", "defn"], how="left")
assert m.name.notna().all(), m[m.name.isna()][["region", "defn"]].drop_duplicates()
d1 = pd.DataFrame({"region": m.region.map(REG), "definition": m.name, "role": m.role,
                   "enters_verdict": m.vote, "period": m.period.map(PER), "variable": m["var"].map(VAR),
                   "change_days": m.delta.round(2), "standard_error_days": m.se.round(2), "P_two_sided": m.p.map(PFMT)})
d1 = d1.sort_values(["region", "variable", "period", "definition"], kind="stable")

w = pd.read_csv(ROOT / "tab_ext/windows.csv")
PER2 = dict(PER, hist="1985-2014 minus 0 ka", ssp585="2070-2099 SSP5-8.5 minus 0 ka", ssp245="2070-2099 SSP2-4.5 minus 0 ka")
IDX = {"summer_pr": ("summer rainfall", "% of 0 ka"), "sdii": ("SDII", "% of 0 ka"), "rx1day": ("Rx1day", "% of 0 ka"),
       "rx5day": ("Rx5day", "% of 0 ka"), "r95ptot": ("R95pTOT", "percentage points"), "cdd": ("CDD", "days")}
rows = []
for _, r in w[w.period.isin(PER2)].iterrows():
    for k, (nm, unit) in IDX.items():
        rows.append({"region": REG[r.region], "period": PER2[r.period], "index": nm, "unit": unit,
                     "change": round(r[k], 2), "P_two_sided": PFMT(r[f"{k}_p"])})
d2 = pd.DataFrame(rows)
for i, d in ((1, d1), (2, d2)):
    d.to_csv(OUT / f"Supplementary_Data_{i}.csv", index=False)
    d.to_excel(OUT / f"Supplementary_Data_{i}.xlsx", index=False)
    print(i, d.shape, d.period.unique())
