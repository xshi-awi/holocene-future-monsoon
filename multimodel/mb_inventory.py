#!/usr/bin/env python3
import re
from pathlib import Path
import pandas as pd

POOL = Path(__import__("os").path.expandvars("$ET_CMIP6_ROOT"))
ACT = {"midHolocene": "PMIP", "piControl": "CMIP", "historical": "CMIP", "ssp585": "ScenarioMIP"}
HERE = Path(__file__).resolve().parent
INV = pd.read_csv(HERE / "inventory_pr.csv")
MODELS = sorted(INV[(INV.experiment == "midHolocene") & (INV.table == "Amon")].model.unique()) + ["AWI-ESM-1-REcoM"]
VARS = ["hus", "ua", "va", "ps", "pr", "evspsbl"]
rows = []
for m in MODELS:
    inst = INV[INV.model == m].institution.iloc[0]
    for exp, act in ACT.items():
        base = POOL / act / inst / m / exp
        if not base.is_dir():
            continue
        for mem in sorted(p.name for p in base.iterdir()):
            for v in VARS:
                d = base / mem / "Amon" / v
                if not d.is_dir():
                    continue
                for g in d.iterdir():
                    vers = sorted(x.name for x in g.iterdir())
                    if not vers:
                        continue
                    fs = sorted((g / vers[-1]).glob("*.nc"))
                    yy = [re.search(r"_(\d{4})\d{2}-(\d{4})\d{2}\.nc$", f.name) for f in fs]
                    yy = [(int(a.group(1)), int(a.group(2))) for a in yy if a]
                    rows.append(dict(model=m, experiment=exp, variable=v, member=mem, grid=g.name, version=vers[-1],
                                     n_files=len(fs), y0=min(a for a, _ in yy) if yy else None,
                                     y1=max(b for _, b in yy) if yy else None,
                                     n_years=sum(b - a + 1 for a, b in yy) if yy else None,
                                     GB=round(sum(f.stat().st_size for f in fs) / 1e9, 2)))
pd.DataFrame(rows).to_csv(HERE / "mb_inventory.csv", index=False)
print(len(rows), "rows")
