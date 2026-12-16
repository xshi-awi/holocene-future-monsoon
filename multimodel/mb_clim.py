#!/usr/bin/env python3
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
POOL = Path(__import__("os").path.expandvars("$ET_CMIP6_ROOT"))
ACT = {"midHolocene": "PMIP", "piControl": "CMIP", "historical": "CMIP", "ssp585": "ScenarioMIP"}
OUT = HERE / "mb" / "cmip"; OUT.mkdir(parents=True, exist_ok=True)
INV = pd.read_csv(HERE / "mb_inventory.csv")
YU = pd.read_csv(HERE / "years_used.csv")
MEMBER = {("CESM2", "historical"): "r4i1p1f1", ("CESM2", "ssp585"): "r4i1p1f1",
          ("GISS-E2-1-G", "historical"): "r1i1p1f2", ("GISS-E2-1-G", "ssp585"): "r1i1p1f2"}
DAILY = {"MPI-ESM1-2-LR": "MPI-ESM1-2-LR", "IPSL-CM6A-LR": "IPSL-CM6A-LR", "CESM2": "CESM2", "MRI-ESM2-0": "MRI-ESM2-0",
         "INM-CM4-8": "INM-CM4-8"}


def years_from(s):
    out = []
    for part in s.split("+"):
        a, b = map(int, part.split("-"))
        out += list(range(a, b + 1))
    return out


def member(model, exp):
    if (model, exp) in MEMBER:
        return MEMBER[(model, exp)]
    if model == "MIROC-ES2L":
        return "r1i1p1f2"
    return "r1i1p1f1"


def files(model, exp, var):
    mem = member(model, exp)
    vv = "hfls" if (model == "NESM3" and var == "evspsbl") else var
    fs = sorted((POOL / ACT[exp]).glob(f"*/{model}/{exp}/{mem}/Amon/{vv}/*/*/*.nc"))
    vers = sorted({f.parent.name for f in fs})
    return [f for f in fs if f.parent.name == vers[-1]], vv


def span(f):
    m = re.search(r"_(\d{4,})\d{2}-(\d{4,})\d{2}\.nc$", f.name)
    return int(m.group(1)), int(m.group(2))


def years(model, exp, varfiles):
    if exp == "historical":
        return list(range(1851, 1901))
    if exp == "ssp585":
        return list(range(2070, 2100))
    key = {"AWI-ESM-1-1-LR": ("AWI-ESM", {"piControl": "pi", "midHolocene": "mh"}),
           "AWI-ESM-1-REcoM": ("AWI-ESM", {"piControl": "pi_f"})}.get(model)
    if key:
        r = YU[(YU.model == key[0]) & (YU.set == key[1][exp])]
        return years_from(r.years.iloc[0])
    if model in DAILY:
        r = YU[(YU.model == DAILY[model]) & (YU.set == {"piControl": "pi", "midHolocene": "mh"}[exp])]
        return years_from(r.years.iloc[0])
    common = None
    for fs in varfiles.values():
        ys = set()
        for f in fs:
            a, b = span(f)
            ys |= set(range(a, b + 1))
        common = ys if common is None else common & ys
    return sorted(common)[-100:]


def cyears(ys):
    ys = sorted(ys); out = []; a = ys[0]; p = ys[0]
    for y in ys[1:] + [None]:
        if y is None or y != p + 1:
            out.append(f"{a}/{p}" if a != p else f"{a}")
            if y is not None:
                a = y
        if y is not None:
            p = y
    return ",".join(out)


def run(model, exp):
    vf = {}
    names = {}
    for v in ("ua", "va", "hus", "ps", "pr", "evspsbl"):
        vf[v], names[v] = files(model, exp, v)
    ys = years(model, exp, vf)
    sel = cyears(ys)
    jobs = []
    for v, fs in vf.items():
        use = [f for f in fs if not (span(f)[1] < ys[0] or span(f)[0] > ys[-1])]
        use = [f for f in use if any(span(f)[0] <= y <= span(f)[1] for y in ys)]
        out = OUT / f"{model}_{exp}_{v}.nc"
        cmd = f"cdo -s -O -f nc4 -z zip_1 ymonmean -selyear,{sel} -mergetime {' '.join(map(str, use))} {out}"
        jobs.append((v, cmd, len(use)))
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda j: subprocess.run(j[1], shell=True, capture_output=True, text=True), jobs))
    for (v, _, n), r in zip(jobs, res):
        print(model, exp, v, names[v], f"{n} files", "years", sel, "OK" if r.returncode == 0 else "FAILED " + r.stderr[-300:],
              flush=True)


if __name__ == "__main__":
    model = sys.argv[1]
    exps = sys.argv[2:] or [e for e in ACT if not INV[(INV.model == model) & (INV.experiment == e)].empty]
    for e in exps:
        run(model, e)
    print("DONE", model, flush=True)
