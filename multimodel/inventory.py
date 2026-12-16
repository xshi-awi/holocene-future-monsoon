#!/usr/bin/env python3
import os, re, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
POOL = Path(os.path.expandvars("$ET_CMIP6_ROOT"))
EXPS = {"midHolocene": "PMIP", "piControl": "CMIP", "historical": "CMIP", "ssp585": "ScenarioMIP", "ssp245": "ScenarioMIP"}
TABLES = ["day", "Amon"]
YRS = re.compile(r"_(\d{4})\d{2,4}-(\d{4})\d{2,4}\.nc$")


def ls(p):
    try:
        return sorted(e.name for e in os.scandir(p) if e.is_dir())
    except (FileNotFoundError, PermissionError, NotADirectoryError):
        return []


rows = []
for exp, act in EXPS.items():
    for inst in ls(POOL / act):
        for model in ls(POOL / act / inst):
            ed = POOL / act / inst / model / exp
            for mem in ls(ed):
                for tab in TABLES:
                    vd = ed / mem / tab / "pr"
                    for grid in ls(vd):
                        vers = ls(vd / grid)
                        if not vers:
                            continue
                        v = vers[-1]
                        files = [e for e in os.scandir(vd / grid / v) if e.name.endswith(".nc")]
                        if not files:
                            continue
                        yy = [tuple(map(int, YRS.search(f.name).groups())) for f in files if YRS.search(f.name)]
                        y0 = min(a for a, b in yy) if yy else None
                        y1 = max(b for a, b in yy) if yy else None
                        nyear = sum(b - a + 1 for a, b in yy) if yy else None
                        gb = sum(f.stat().st_size for f in files) / 1e9
                        rows.append(dict(model=model, institution=inst, experiment=exp, table=tab, member=mem, grid=grid,
                                         version=v, n_files=len(files), y0=y0, y1=y1, n_years=nyear, GB=round(gb, 2)))
    print("done", exp, len(rows), flush=True)

df = pd.DataFrame(rows)
df.to_csv(HERE / "inventory_pr.csv", index=False)
d = df[df.table == "day"]
cnt = d.groupby(["model", "experiment"]).member.nunique().unstack().fillna(0).astype(int)
print(cnt.to_string())
