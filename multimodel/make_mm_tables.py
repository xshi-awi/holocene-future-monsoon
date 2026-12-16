#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[0] / "paper" / "npj" / "si_tables"
OURS = "AWIESM2 (this study)"
R8 = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
RNAME = {"SAS": "S Asia", "EAS": "E Asia", "WNP": "WN Pacific", "NAF": "N Africa", "NAM": "N America",
         "SAM": "S America", "SAF": "S Africa", "AUS": "Australia"}
IDX = ["b17on", "b17wd", "summer_pr", "sdii", "rx1day", "r95ptot"]
ILAB = {"b17on": "Onset", "b17wd": "Withdrawal", "summer_pr": "Summer rain", "sdii": "SDII", "rx1day": "Rx1day",
        "r95ptot": "R95pTOT"}
UNIT = {"b17on": "days", "b17wd": "days", "summer_pr": "\\%", "sdii": "\\%", "rx1day": "\\%", "r95ptot": "pp"}
M = lambda v: f"{v:+.1f}".replace("-", "$-$").replace("+", "$+$")
rng = lambda s: s.replace("-", "--").replace("+", " and ")

INST = {"AWI-ESM-1-1-LR": "AWI", "AWI-ESM-1-REcoM": "AWI", "CESM2": "NCAR", "EC-Earth3-LR": "EC-Earth",
        "FGOALS-f3-L": "CAS", "FGOALS-g3": "CAS", "GISS-E2-1-G": "NASA GISS", "HadGEM3-GC31-LL": "NERC/MOHC",
        "INM-CM4-8": "INM", "IPSL-CM6A-LR": "IPSL", "MIROC-ES2L": "MIROC", "MPI-ESM1-2-LR": "MPI-M",
        "MRI-ESM2-0": "MRI", "NESM3": "NUIST", "NorESM1-F": "NCC", "NorESM2-LM": "NCC"}
REF = {"AWI-ESM-1-1-LR": "Sidorenko2015", "AWI-ESM-1-REcoM": "Sidorenko2015,SchourupKristensen2014",
       "CESM2": "Danabasoglu2020", "EC-Earth3-LR": "Doscher2022", "FGOALS-f3-L": "GuoY2020", "FGOALS-g3": "LiL2020",
       "GISS-E2-1-G": "Kelley2020", "HadGEM3-GC31-LL": "Williams2018", "INM-CM4-8": "Volodin2018",
       "IPSL-CM6A-LR": "Boucher2020", "MIROC-ES2L": "Hajima2020", "MPI-ESM1-2-LR": "Mauritsen2019",
       "MRI-ESM2-0": "Yukimoto2019", "NESM3": "Cao2018", "NorESM1-F": "GuoC2019", "NorESM2-LM": "Seland2020"}
DAILY = {"AWI-ESM-1-1-LR", "AWI-ESM-1-REcoM", "CESM2", "IPSL-CM6A-LR", "MPI-ESM1-2-LR", "MRI-ESM2-0", "INM-CM4-8"}
BUDGET = DAILY | {"FGOALS-f3-L", "GISS-E2-1-G", "MIROC-ES2L", "NESM3", "NorESM1-F"}
NOTE = {("CESM2", "pi"): "a", ("IPSL-CM6A-LR", "mh"): "b", ("MRI-ESM2-0", "pi"): "c"}
MEMB = {"CESM2": "r1i1p1f1\\textsuperscript{d}", "GISS-E2-1-G": "r1i1p1f1\\textsuperscript{e}",
        "HadGEM3-GC31-LL": "r1i1p1f1\\textsuperscript{f}", "MIROC-ES2L": "r1i1p1f2"}
L = pd.read_csv(HERE / "lv_mm.csv")
L = L[~L.model.str.startswith("AWIESM2")]
rows = []
for m in sorted(INST, key=lambda s: s.lower()):
    g = L[L.model == m].groupby("period").first()
    mh = rng(g.loc["mh", "years"]) if "mh" in g.index else "--"
    pi = rng(g.loc["mh", "years_ref"] if "mh" in g.index else g.loc["ssp585", "years_ref"])
    if (m, "mh") in NOTE:
        mh += f"\\textsuperscript{{{NOTE[(m, 'mh')]}}}"
    if (m, "pi") in NOTE:
        pi += f"\\textsuperscript{{{NOTE[(m, 'pi')]}}}"
    fut = "yes" if "ssp585" in g.index else "--"
    use = ", ".join([u for u, ok in (("P", True), ("D", m in DAILY), ("B", m in BUDGET)) if ok])
    rows.append(f"{m} & {INST[m]} & {mh} & {pi} & {fut} & {MEMB.get(m, 'r1i1p1f1')} & {use} & \\citet{{{REF[m]}}} \\\\")
tex = ["\\begin{tabular}{lllllll>{\\raggedright\\arraybackslash}p{29mm}}", "\\toprule",
       "Model & Institution & midHolocene & piControl & SSP5-8.5 & Member & Use & Reference \\\\", "\\midrule",
       *rows, "\\bottomrule", "\\end{tabular}"]
(OUT / "tab_mm_models.tex").write_text("\n".join(tex) + "\n")

A = pd.read_csv(HERE / "agreement.csv")
tex = ["\\begin{tabular}{lll" + "r" * 8 + "}", "\\toprule",
       " & & & " + " & ".join(RNAME[r].rpartition(" ")[0] for r in R8) + " \\\\",
       "Period & Quantity & & " + " & ".join(RNAME[r].rpartition(" ")[2] for r in R8) + " \\\\", "\\midrule"]
for per, plab in (("mh", "Mid-Holocene"), ("ssp585", "SSP5-8.5")):
    for n, k in enumerate(IDX):
        g = A[(A.period == per) & (A["index"] == k)].set_index("region").reindex(R8)
        lab = plab if n == 0 else ""
        tex.append(f"{lab} & {ILAB[k]} ({UNIT[k]}) & This study & " + " & ".join(M(v) for v in g.ours) + " \\\\")
        tex.append(" & & Models & " + " & ".join(f"{int(a)} ({int(b)})" for a, b in zip(g.n_same, g.n_same_sig)) + " \\\\")
    tex.append("\\midrule" if per == "mh" else "\\bottomrule")
tex.append("\\end{tabular}")
(OUT / "tab_mm_agree.tex").write_text("\n".join(tex) + "\n")

RB = pd.read_csv(HERE / "range_robust.csv")
SG = pd.read_csv(HERE / "sigma.csv")
cnt = RB.groupby(["model", "rtype", "index"]).robust.sum()
sg = SG[SG.period == "ssp585"].groupby(["model", "index"])[["out2", "out2r2"]].sum()
VER_C = [("pi", "PI, last 100 yr"), ("mhpi", "MH and PI, last 100 yr"), ("pi_full", "PI, full length"),
         ("mhpi_full", "MH and PI, full length"), ("out2", "$2\\sigma_{30}$"), ("out2r2", "$2\\sqrt{2}\\sigma_{30}$")]
VER_O = [("ka0", "0 ka"), ("ka8ka0", "8 ka and 0 ka"), ("ka6ka0", "6 ka and 0 ka"), ("holo", "Holocene, 272 windows"),
         ("out2", "$2\\sigma_{30}$"), ("out2r2", "$2\\sqrt{2}\\sigma_{30}$")]
ML = ["MPI-ESM1-2-LR", "IPSL-CM6A-LR", "CESM2", "MRI-ESM2-0", "INM-CM4-8", "AWI-ESM", OURS]
NAME = {"AWI-ESM": "AWI-ESM-1", OURS: "This study"}
tex = ["\\begin{tabular}{ll" + "c" * len(IDX) + "}", "\\toprule",
       "Model & Reference & " + " & ".join(ILAB[k] for k in IDX) + " \\\\", "\\midrule"]
for i, m in enumerate(ML):
    for n, (v, lab) in enumerate(VER_O if m == OURS else VER_C):
        vals = []
        for k in IDX:
            if v.startswith("out"):
                x = sg.loc[(m, k), v] if (m, k) in sg.index else None
            else:
                x = cnt.loc[(m, v, k)] if (m, v, k) in cnt.index else None
            vals.append("--" if x is None else f"{int(x)}")
        tex.append(f"{NAME.get(m, m) if n == 0 else ''} & {lab} & " + " & ".join(vals) + " \\\\")
    tex.append("\\midrule" if i < len(ML) - 1 else "\\bottomrule")
tex.append("\\end{tabular}")
(OUT / "tab_mm_range.tex").write_text("\n".join(tex) + "\n")
print("written", *(OUT / f for f in ("tab_mm_models.tex", "tab_mm_agree.tex", "tab_mm_range.tex")))
