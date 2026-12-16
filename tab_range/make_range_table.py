#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "paper/npj/si_tables"; OUT.mkdir(parents=True, exist_ok=True)
SHORT = {"SAS": "S Asia", "EAS": "E Asia", "WNP": "WN Pacific", "NAF": "N Africa", "NAM": "N America",
         "SAM": "S America", "SAF": "S Africa", "AUS": "Australia"}
CONF = [(30, 30, "excl"), (30, 30, "incl"), (20, 20, "excl"), (50, 50, "excl"), (30, 10, "excl")]
VARS = [("T", "on", "Onset"), ("T", "wd", "Withdrawal"), ("T", "len", "Season length"),
        ("I", "summer_pr", "Summer rainfall"), ("I", "sdii", "SDII"), ("I", "rx1day", "Rx1day"),
        ("I", "rx5day", "Rx5day"), ("I", "r95ptot", "R95pTOT"), ("I", "cdd", "CDD")]
T = pd.read_csv(HERE / "timing_range.csv"); I = pd.read_csv(HERE / "intensity_range.csv")
I = I[~I.region.isin(["NH", "SH"])]
lines = [r"\begin{tabularx}{\textwidth}{llccccccc>{\raggedright\arraybackslash}X}", r"\toprule",
         r"Scenario & Quantity & 30 yr & 30 yr & 20 yr & 50 yr & 30 yr & Solar & All & Regions outside \\",
         r" & & main & with 8.2 ka & & & sliding & long. & choices & for every choice \\", r"\midrule"]
for scn, lab in (("ssp585", "SSP5-8.5"), ("ssp245", "SSP2-4.5")):
    for k, (src, var, name) in enumerate(VARS):
        tab = T[(T.frame == "dVE")] if src == "T" else I
        g = tab[(tab["var"] == var) & (tab.scn == scn)]
        cells = []
        for L, st, ev in CONF:
            c = g[(g.L == L) & (g.step == st) & (g.ev82 == ev)]
            assert len(c) == 8, (scn, var, L, st, ev, len(c))
            cells.append(str(int(c.outside.sum())))
        if src == "T":
            c = T[(T.frame == "lam") & (T["var"] == var) & (T.scn == scn) & (T.L == 30) & (T.step == 30) & (T.ev82 == "excl")]
            cells.append(str(int(c.outside.sum())) if len(c) == 8 else "--")
        else:
            cells.append("--")
        allc = g.groupby("region").outside.all()
        cells.append(str(int(allc.sum())))
        regs = ", ".join(SHORT[r] for r in SHORT if allc.get(r, False))
        lines.append(f"{lab if k == 0 else ''} & {name} & " + " & ".join(cells) + f" & {regs or 'none'} \\\\")
    lines.append(r"\midrule" if scn == "ssp585" else r"\bottomrule")
lines.append(r"\end{tabularx}")
(OUT / "tab_range_sens.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
