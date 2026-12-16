#!/usr/bin/env python3
import re
import sys
from pathlib import Path
import pandas as pd
import defnames as DN
assert sys.argv[1:] in ([], ["npj"]), "usage: make_si_tables.py [npj]"
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
OUT = ROOT / "paper/npj/si_tables"
OUT.mkdir(parents=True, exist_ok=True)
REG = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
FULL = {"SAS": "South Asia", "EAS": "East Asia", "WNP": "Western North Pacific", "NAF": "North Africa",
        "NAM": "North America", "SAM": "South America", "SAF": "Southern Africa", "AUS": "Australia"}
CONT, CONT_NEXT = r"(continued)", r"(continued on next page)"

DESC = {
 ("SAS", "exist_regdef"): "India area-mean cumulative anomaly, with onset after its minimum and withdrawal at its maximum",
 ("SAS", "M18_sens"): "Local cumulative-anomaly minimum and maximum nearest the all-India dates",
 ("SAS", "SA14"): "Fractional accumulation 20% / 80% of the annual total, per cell",
 ("SAS", "WL02"): "RR = R - R_Jan >= 5 mm/day on harmonic pentad climatology",
 ("SAS", "KU06"): "Normalised pentad index NPI > 0.618, harmonic climatology",
 ("SAS", "AS88"): "Kerala: P >= T and 5-day mean from that day >= T after 1 May; revival after >= 10 light days; onset only",
 ("SAS", "MR14"): "First wet day of a 5-day spell above the local mean spell total, no 10-day dry spell in 30 days; onset only",
 ("SAS", "B17"): "Local cumulative anomaly from first-harmonic start (core version)",
 ("SAS", "exist_R4_sens"): "B17 on the sector domain",
 ("SAS", "exist_R1_sens"): "NM16 on the sector domain",
 ("SAS", "exist_R2_sens"): "SA14 20% / 80% on the sector-domain mean",
 ("SAS", "exist_R3_sens"): "ZW08 RR >= 5 mm/day (WL02 rule) on the sector domain, median",
 ("SAS", "AS88_abs_sens"): "AS88 with the original 10 mm/day",
 ("SAS", "AS88_rel_sens"): "AS88 with T scaled by the moving JJAS climatology",
 ("EAS", "exist_regdef"): "RR = R - R_Jan >= 5 mm/day on harmonic pentad climatology",
 ("EAS", "KU06"): "NPI = (P - Pmin)/(Pmax - Pmin) on smoothed harmonic climatology",
 ("EAS", "KU06jp_sens"): "KU06 on the area-mean climatology of their Japan box",
 ("EAS", "Kong17"): "Self-organising-map stages of the land daily climatology",
 ("EAS", "Kong17pre_sens"): "KON17 with onset at the pre-mei-yu stage",
 ("EAS", "Kong17yr_sens"): "KON17 nodes applied to each year's own daily field",
 ("EAS", "exist_R1"): "Area-mean cumulative anomaly from 1 Jan on the sector domain",
 ("EAS", "LM01_land_sens"): "NM16 rule on the land area mean of the WL02 cells",
 ("EAS", "exist_R2"): "Cumulative fraction of the annual total reaches 20% / 80%",
 ("EAS", "SA14_land_sens"): "SA14 rule on the land area mean of the WL02 cells",
 ("EAS", "exist_R3_sens"): "ZW08 RR rule (WL02 rule) on the sector domain",
 ("EAS", "exist_R4"): "B17 core local yearly dates, area-weighted median",
 ("WNP", "exist_regdef"): "RR = R - R_Jan >= 5 mm/day on harmonic pentad climatology",
 ("WNP", "KU06_WW"): "Kitoh-Uchiyama NPI on smoothed harmonic pentad climatology",
 ("WNP", "LM01_WW"): "Area-mean cumulative anomaly from 1 Jan relative to the moving annual mean",
 ("WNP", "SA14_WW"): "Fractional accumulation 20% / 80% of the area-mean rain",
 ("WNP", "DUN16_WW"): "Dunning grid-point cumulative anomaly in climatological windows",
 ("WNP", "B17_WW"): "B17 core cumulative anomaly from harmonic search windows",
 ("WNP", "exist_R1_sens"): "NM16 on the sector domain (domain variant of LM01)",
 ("WNP", "exist_R2_sens"): "SA14 20% / 80% on the sector domain",
 ("WNP", "exist_R3_sens"): "ZW08 RR (WL02 rule) on the sector domain",
 ("WNP", "exist_R4_sens"): "B17 core on the sector domain",
 ("NAF", "exist_regdef"): "ITCZ northward jump: max 20-day rain increase at the ITCZ latitude",
 ("NAF", "exist_regdef_VEwin_sens"): "SHI25 with the search window shifted with the vernal equinox",
 ("NAF", "exist_regdef_ruleP_sens"): "SHI25 with onset on the day before the largest 1-day rain increase in 1 Jun-31 Jul",
 ("NAF", "exist_regdef_lat0ka_sens"): "SHI25 at the fixed 0 ka ITCZ latitude 8.45N",
 ("NAF", "exist_regdef_lat1550_sens"): "SHI25 with the ITCZ latitude from 2015-2100 only",
 ("NAF", "exist_regdef_latmov_sens"): "SHI25 with a 31-yr moving ITCZ latitude",
 ("NAF", "exist_R1"): "Area-mean cumulative anomaly relative to the moving annual mean (NM16)",
 ("NAF", "exist_R2"): "20% / 80% of the calendar-year total",
 ("NAF", "exist_R3"): "ZW08 RR >= 5 mm/day on moving climatologies, median",
 ("NAF", "exist_R4"): "Grid-point cumulative anomaly (B17 core), median",
 ("NAF", "FL06"): "Index of standardized rain in 7.5-20N minus 0-7.5N (10W-10E), first >= 20-day positive run; onset only",
 ("NAF", "FL06_land_sens"): "FL06 with land cells only",
 ("NAF", "SJ10"): "Objective Sultan-Janicot jump, rain at 5N below 10N",
 ("NAF", "SJ15_sens"): "SJ03 comparing 5N with 15N",
 ("NAF", "LeB02"): "Wet-day frequency jump from 5N to 10N; objective rule defined in this study",
 ("NAF", "Dunning16"): "Grid-point cumulative anomaly in climatological windows",
 ("NAF", "Dunning16_dom_sens"): "DUN16 on a wider land domain (105 cells)",
 ("NAF", "JM25"): "Grid-point LM01 with a 101-member date perturbation",
 ("NAF", "LM01grid_sens"): "JM25 without perturbation (grid-point LM01)",
 ("NAF", "Marteau09"): "Agronomic: >= 20 mm in 1-2 rainy days, no dry spell; onset only",
 ("NAF", "Marteau09_rel_sens"): "MAR09 with thresholds scaled by the moving annual mean",
 ("NAF", "Sivakumar88"): "3-day total >= 20 mm after 1 May, no dry spell > 7 days in 30 days; withdrawal after 1 Sep before 20 dry days",
 ("NAF", "Sivakumar88_rel_sens"): "SIV88 with relative thresholds",
 ("NAM", "exist_regdef"): "Grid-point cumulative anomaly (Dunning rule), core cells",
 ("NAM", "exist_R1"): "Area-mean cumulative anomaly from 1 Jan on the sector domain",
 ("NAM", "exist_R2"): "Daily cumulative fraction of the annual total 20% / 80%",
 ("NAM", "exist_R3"): "ZW08 local RR >= 5 mm/day on moving climatology, median",
 ("NAM", "exist_R4"): "B17 core local yearly dates, median",
 ("NAM", "lm01_core"): "Core area-mean cumulative anomaly from 1 Jan",
 ("NAM", "sa14_core"): "Pentad fractional accumulation 20% / 80%, core cells",
 ("NAM", "sa14_box_sens"): "SA14 on the North American box of the original paper",
 ("NAM", "grantz07_core"): "Day of 10% / 90% of the May-Oct window total",
 ("NAM", "grantz07_JAS_sens"): "GRA07 with the Jul-Sep window of the original paper",
 ("NAM", "a12_core"): ">= 6 of 8 pentads below and >= 6 of 8 above the annual-mean rate (5 of 8 if no date)",
 ("NAM", "gf21"): "Haar-wavelet transform of pentad rain, maximum and minimum",
 ("NAM", "gf21_core_sens"): "GF21 on the core cells",
 ("NAM", "g13_eq"): ">= 3 days above T on the moving daily climatology; onset only",
 ("NAM", "g13_orig_sens"): "GEI13 with the original 1.3 mm/day",
 ("NAM", "g13_gf21yr_sens"): "Yearly pentad version of GEI13 (Garcia-Franco et al. 2021)",
 ("NAM", "higgins99_sw_eq"): ">= 5 days of SW Mexico mean rain >= T after 1 May; onset only",
 ("NAM", "higgins99_sw_orig_sens"): "HIG99 with the original 2.0 mm/day",
 ("NAM", "higgins99_sw_mov_sens"): "HIG99 with T scaled by the moving annual mean",
 ("NAM", "higgins99_nw_eq_sens"): "HIG99 on the NW Mexico grid points, T = 1.44 mm/day, the model equivalent of the original 1.0 mm/day",
 ("NAM", "higgins99_nw_orig_sens"): "HIG99 on the NW Mexico grid points with the original 1.0 mm/day",
 ("SAM", "exist_regdef"): "LM01 area-mean cumulative anomaly from 1 Jul over land in 20-10S, 60-50W",
 ("SAM", "exist_R1"): "LM01 method (NM16 form) on the sector domain",
 ("SAM", "exist_R2"): "Jul-Jun cumulative fraction 20% / 80%",
 ("SAM", "exist_R3"): "ZW08 RR = R - R_Jul >= 5 mm/day, harmonic climatology",
 ("SAM", "exist_R4"): "Harmonic start plus LM01 extremum per cell, median",
 ("SAM", "LM07"): "Per-cell accumulation from before the driest month",
 ("SAM", "LM07_dom_sens"): "LM07 on the sector domain",
 ("SAM", "B17"): "B17 full rule: derivative of the smoothed accumulated anomaly",
 ("SAM", "B17_dom_sens"): "B17D on the sector domain",
 ("SAM", "GAN04P"): "Pentad rain > T and >= 6 of next 8 pentads > T (rain part)",
 ("SAM", "GAN04P_abs_sens"): "GAN04P with the paper's 4 mm/day",
 ("SAM", "GAN04P_mov_sens"): "GAN04P with T mapped on the moving climatology",
 ("SAM", "MAR01"): "Pentad rain thresholds with 6 of 8 pentads before and after",
 ("SAM", "MAR01_abs_sens"): "MAR01 with the original 4 / 3.5 / 4.5 mm/day",
 ("SAM", "MAR01_mov_sens"): "MAR01 with moving quantile-mapped thresholds",
 ("SAM", "NFR11"): "Pentad threshold track on four 5 x 5 deg boxes; onset only",
 ("SAM", "NFR11_mov_sens"): "NFR11 with T = moving mean rain rate over land in 5N-30S, 75-35W",
 ("SAF", "exist_regdef"): "Dunning grid-point cumulative anomaly, weighted median",
 ("SAF", "exist_R1"): "Area-mean cumulative anomaly from 1 Jul (NM16 / LM01)",
 ("SAF", "exist_R2"): "Jul-Jun cumulative fraction 20% / 80%",
 ("SAF", "exist_R3"): "ZW08 RR = R - R_Jul >= 5 mm/day, harmonic climatology",
 ("SAF", "exist_R4"): "B17 core, per-cell LM01 extremes from the harmonic start",
 ("SAF", "ROF20"): "Per-cell 10% / 90% of the Jul-Jun total, median",
 ("SAF", "TAD05eq"): "Agronomic: >= 25 mm in 10 days and >= 20 mm in the next 20 days, both scaled to the model",
 ("SAF", "TAD05raw_sens"): "TAD05 with the original 25 mm and 20 mm",
 ("SAF", "TAD05rel_sens"): "TAD05 with thresholds scaled by the moving NDJFM mean",
 ("SAF", "TAD05eq_SAZW_sens"): "TAD05 on the Tadross et al. region",
 ("SAF", "FRAC15_sens"): "Per-cell 15% / 85% of the 1 Sep-30 Apr season total",
 ("SAF", "LM01land_sens"): "LM01 on the land-domain area mean",
 ("AUS", "exist_regdef"): "LM01 area-mean cumulative anomaly from 1 Jul, N Australia",
 ("AUS", "exist_R1_sens"): "Same LM01 method on the sector domain (NM16 form)",
 ("AUS", "exist_R2"): "Jul-Jun cumulative fraction 20% / 80%",
 ("AUS", "exist_R3"): "ZW08 local RR = R - R_Jul >= 5 mm/day, climatology, median",
 ("AUS", "exist_R4"): "B17 core local yearly dates, median",
 ("AUS", "SWS08"): "Per-cell 15% / 85% of the 1 Sep-30 Apr season total",
 ("AUS", "SWS08_amean_sens"): "SWS08 on the area-mean series",
 ("AUS", "LO07eq"): "Accumulation from 1 Sep reaches a model-equivalent 50 mm; onset only",
 ("AUS", "LO07_50mm_sens"): "LO07 with the original 50 mm",
}
SRC = {
 ("EAS", "exist_regdef"): "Wang & LinHo 2002; Zhang & Wang 2008",
 ("EAS", "exist_R1"): "Noska & Misra 2016; Liebmann & Marengo 2001",
 ("NAM", "exist_regdef"): "Dunning et al. 2016; Liebmann et al. 2008",
 ("SAM", "B17"): "Bombardi et al. 2017; Bombardi & Carvalho 2009",
 ("SAM", "exist_R4"): "Bombardi et al. 2017; Liebmann & Marengo 2001",
 ("SAF", "TAD05eq"): "Tadross et al. 2005; Moeletsi & Walker 2012",
 ("SAF", "TAD05raw_sens"): "Tadross et al. 2005; Moeletsi & Walker 2012",
 ("SAF", "TAD05rel_sens"): "Tadross et al. 2005",
 ("AUS", "exist_regdef"): "Liebmann & Marengo 2001; Uehling & Misra 2020",
 ("NAF", "SJ10"): "Sultan & Janicot 2003; Fitzpatrick et al. 2015",
 ("NAF", "SJ15_sens"): "Sultan & Janicot 2003; Fitzpatrick et al. 2015",
 ("NAM", "g13_gf21yr_sens"): "Geil et al. 2013; Garcia-Franco et al. 2021",
}


def cite(s):
    m = re.search(r"\b(19|20)\d{2}\b", s)
    assert m, s
    auth = re.sub(r"\b[A-Z]\.(?:-?[A-Z]\.)*", "", s[:m.start()])
    if "et al" in auth:
        names = [auth.split("et al")[0].strip(" ,"), "", ""]
    else:
        names = [n.strip() for n in re.split(r",|&| and ", auth) if n.strip()]
    a = names[0] + (" et al." if len(names) > 2 else (" & " + names[1] if len(names) == 2 else ""))
    return f"{a} {m.group(0)}"


def short_src(r, d, s, D):
    if (r, d) in SRC:
        return SRC[(r, d)]
    s = str(s).strip()
    if s.startswith("data_regdef") or s.startswith("this folder"):
        return "Shi et al. 2025"
    if s.startswith("as "):
        par = s[3:].strip()
        return short_src(r, par, D.set_index("defn").loc[par, "source"], D)
    return cite(s)


SPECIAL = re.compile(r">=|<=|[\\&%$#_{}~^<>]")
MAP = {">=": r"$\geq$", "<=": r"$\leq$", ">": r"$>$", "<": r"$<$", "\\": r"\textbackslash{}", "&": r"\&",
       "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
       "^": r"\textasciicircum{}"}


def tex(s):
    return SPECIAL.sub(lambda m: MAP[m.group(0)], str(s))


def num(x, nd=1, star=False):
    if pd.isna(x):
        return "--"
    v = f"{abs(x):.{nd}f}"
    neg = x < 0 and float(v) != 0
    return ("$-$" if neg else "") + v + ("*" if star else "")


MON = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"


def en_desc(t):
    t = re.sub(r"\b(\d+(?:\.\d+)?)([NSEW])-(\d+(?:\.\d+)?)([NSEW])\b", r"\1$^\\circ$\2--\3$^\\circ$\4", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)([NSEW])\b", r"\1--\2$^\\circ$\3", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)([NSEW])\b", r"\1$^\\circ$\2", t)
    t = re.sub(r"\b(\d{4})-(\d{4})\b", r"\1--\2", t)
    t = t.replace("5 x 5 deg", r"5$^\circ$ $\times$ 5$^\circ$").replace("mm/day", r"mm day$^{-1}$")
    t = t.replace("m/s", r"m s$^{-1}$").replace("Normalised", "Normalized").replace("organising", "organizing")
    t = t.replace("W m-2", r"W m$^{-2}$")
    t = re.sub(r"R - R\\_(Jan|Jul)", r"$R - R_\\mathrm{\1}$", t)
    t = re.sub(r"\b(%s)-(?=(?:%s|\d))" % (MON, MON), r"\1--", t)
    t = re.sub(r"(?<=\d)-(?=\d)", "--", t)
    t = t.replace("theta-se", r"$\theta_\mathrm{se}$").replace("theta-e", r"$\theta_\mathrm{e}$")
    t = t.replace("(P - Pmin)/(Pmax - Pmin)", r"$(P - P_\mathrm{min})/(P_\mathrm{max} - P_\mathrm{min})$")
    return t


def plain_desc(t):
    t = re.sub(r"\b(\d+(?:\.\d+)?)([NSEW])-(\d+(?:\.\d+)?)([NSEW])\b", "\\1°\\2–\\3°\\4", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)([NSEW])\b", "\\1–\\2°\\3", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)([NSEW])\b", "\\1°\\2", t)
    t = re.sub(r"\b(\d{4})-(\d{4})\b", "\\1–\\2", t)
    t = t.replace("5 x 5 deg", "5° × 5°").replace("mm/day", "mm day⁻¹").replace("m/s", "m s⁻¹")
    t = t.replace("W m-2", "W m⁻²").replace(">=", "≥").replace("<=", "≤")
    t = t.replace("R - R_", "R − R_")
    t = re.sub(r"\b(%s)-(?=(?:%s|\d))" % (MON, MON), "\\1–", t)
    t = re.sub(r"(?<=\d)-(?=\d)", "–", t)
    t = t.replace("theta-se", "θse").replace("theta-e", "θe")
    t = t.replace("(P - Pmin)/(Pmax - Pmin)", "(P − Pmin)/(Pmax − Pmin)")
    return t.replace("Normalised", "Normalized").replace("organising", "organizing")


M = pd.read_csv(ROOT / "tab_ens/members.csv")
U = M[["region", "defn", "vote"]].drop_duplicates().set_index(["region", "defn"])
assert not U.index.duplicated().any()
L = [r"\begingroup\scriptsize\setlength{\tabcolsep}{2.4pt}\renewcommand{\arraystretch}{1.05}",
     r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{6.4cm}"
     r">{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}p{2.5cm}@{}}"]
HEAD = r"Definition & Description & Source & Role \\"
NC1 = 4
L += [r"\toprule", HEAD, r"\midrule", r"\endfirsthead",
      r"\multicolumn{%d}{@{}l}{%s}\\" % (NC1, CONT), r"\toprule", HEAD, r"\midrule", r"\endhead",
      r"\multicolumn{%d}{r@{}}{%s}\\" % (NC1, CONT_NEXT), r"\endfoot", r"\bottomrule", r"\endlastfoot"]
n_tot = n_vote = 0
X1 = []
for k, r in enumerate(REG):
    D = pd.read_csv(ROOT / f"data_ens/{r}/defs.csv")
    L.append(r"\multicolumn{4}{@{}l}{\textbf{" + FULL[r] + r"}} \\*")
    for i, x in D.reset_index(drop=True).iterrows():
        u = U.loc[(r, x.defn)]
        desc = DESC[(r, x.defn)]
        assert len(desc) <= 125, (r, x.defn, len(desc))
        cells = [tex(DN.name(r, x.defn)).replace(" ", "~"), en_desc(tex(desc)), tex(short_src(r, x.defn, x.source, D)),
                 tex(DN.role(r, x.defn))]
        X1.append({"Region": FULL[r], "Definition": DN.name(r, x.defn),
                   "Description": plain_desc(desc), "Source": short_src(r, x.defn, x.source, D),
                   "Role": DN.role(r, x.defn)})
        L.append(" & ".join(cells) + r" \\")
        n_tot += 1; n_vote += bool(u.vote)
    if k < len(REG) - 1:
        L.append(r"\midrule")
L += [r"\end{longtable}", r"\endgroup"]
assert n_tot == len(U) == len(DESC) == 118 and n_vote == 64, (n_tot, len(U), len(DESC), n_vote)
(OUT / "tab_s1_definitions.tex").write_text("\n".join(L) + "\n")
print("S1 rows", n_tot, "voting", n_vote)

S = pd.read_csv(ROOT / "tab_ens/summary.csv")
S = S[(S.set == "P") & S.period.isin(["holo", "holo75", "fut585", "fut245"]) & S["var"].isin(["on_dVE", "wd_dVE", "len"])]
S = S.set_index(["region", "period", "var"])
PER = [("holo", r"8 ka $-$ 0 ka"), ("holo75", r"7.5 ka $-$ 0 ka"), ("fut585", r"SSP5-8.5 $-$ 0 ka"), ("fut245", r"SSP2-4.5 $-$ 0 ka")]
VAR = [("on_dVE", "onset"), ("wd_dVE", "withdrawal"), ("len", "length")]
VERD = {k: k for k in ("consensus", "majority", "lean", "divergent")}
L = [r"\begingroup\scriptsize\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.05}",
     r"\begin{longtable}{@{}llcccrccr@{}}"]
HEAD = r"Period & Variable & $n$ & Pos./neg. & Sig. & Median & IQR & Verdict & Region-specific \\"
NC2 = 9
L += [r"\toprule", HEAD, r"\midrule", r"\endfirsthead",
      r"\multicolumn{%d}{@{}l}{%s}\\" % (NC2, CONT), r"\toprule", HEAD, r"\midrule", r"\endhead",
      r"\multicolumn{%d}{r@{}}{%s}\\" % (NC2, CONT_NEXT), r"\endfoot", r"\bottomrule", r"\endlastfoot"]
for k, r in enumerate(REG):
    L.append(r"\multicolumn{9}{@{}l}{\textbf{" + FULL[r] + r"}} \\*")
    for j, (p, plab) in enumerate(PER):
        for i, (v, vlab) in enumerate(VAR):
            x = S.loc[(r, p, v)]
            cells = [plab if i == 0 else "", vlab, str(int(x.n)),
                     f"{int(x.n_pos)}/{int(x.n_neg)}", f"{int(x.sig_major)}/{int(x.sig_minor)}", num(x["median"]),
                     "[" + num(x.q25) + ", " + num(x.q75) + "]", VERD[x.verdict],
                     num(x.regdef, star=bool(x.regdef_p < 0.05))]
            L.append(" & ".join(cells) + r" \\" + ("*" if i < len(VAR) - 1 else ""))
        if j < len(PER) - 1:
            L.append(r"\cmidrule(l){1-9}")
    if k < len(REG) - 1:
        L.append(r"\midrule")
L += [r"\end{longtable}", r"\endgroup"]
(OUT / "tab_s2_consistency.tex").write_text("\n".join(L) + "\n")
print("S2 rows", len(S))

NOTE1 = ("Supplementary Table 1. Onset and withdrawal definitions of the eight regions. Names are author-year codes of "
         "the source paper. The role column marks the region-specific definition of each region, the main version of "
         "each other method, and sensitivity variants, which carry the suffix (var.) and name the method they vary. The "
         "sector domain is the sector box within the 0 ka monsoon domain. B17 core is the grid-point cumulative anomaly "
         "method of Bombardi et al. (2017) without its smoothing, derivative test and outlier screening (Methods). T is "
         "the rainfall threshold of the source paper scaled to the 0 ka climate of the model (Methods). Only the 64 "
         "definitions that are not variants enter the verdicts.")
from openpyxl.styles import Font, Alignment
UP = ROOT / "paper/npj/si_tables_upload"
UP.mkdir(parents=True, exist_ok=True)
WID = {"Description": 62, "Source": 34, "Role": 22, "Region": 22, "Definition": 16}
fn = "Table_S1_definitions.xlsx"
with pd.ExcelWriter(UP / fn, engine="openpyxl") as xw:
    sheet = "Table S1"
    pd.DataFrame(X1).to_excel(xw, sheet_name=sheet, index=False)
    pd.DataFrame({"Notes": [NOTE1]}).to_excel(xw, sheet_name="Notes", index=False)
    ws = xw.sheets[sheet]
    for c in ws[1]:
        c.font = Font(bold=True); c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[c.column_letter].width = WID.get(c.value, 12)
    ws.freeze_panes = "A2"
    wn = xw.sheets["Notes"]; wn.column_dimensions["A"].width = 120
    wn["A2"].alignment = Alignment(wrap_text=True, vertical="top")
print("xlsx", UP / fn, len(X1), "rows")

B = pd.read_csv(ROOT / "tab_mb/mb_regional.csv")
TERMS = ["dP", "dE", "dTH", "dDY", "dNL", "dSRF", "dTE"]
clos = (B[TERMS[1:]].sum(1) - B.dP).abs().max()
assert clos < 0.01, clos
B = B.set_index(["period", "region", "season"])
TH = (r"$\delta P$ & $\delta E$ & $\delta\mathit{TH}$ & $\delta\mathit{DY}$ & $\delta\mathit{NL}$ & "
      r"$\delta S$ & $\delta\mathit{TE}$")
L = [r"\begingroup\scriptsize\setlength{\tabcolsep}{2.2pt}",
     r"\begin{tabular}{@{}l" + "r" * 7 + "c" + "r" * 7 + r"@{}}",
     r"\toprule",
     r" & \multicolumn{7}{c}{Main season (MJJAS / NDJFM)} & & \multicolumn{7}{c}{Alternative season (JJAS / DJFM)} \\",
     r"\cmidrule(lr){2-8}\cmidrule(l){10-16}",
     r"Region & " + TH + " & & " + TH + r" \\"]
PER3 = [("holo", r"8 ka $-$ 0 ka"), ("holo75", r"7.5 ka $-$ 0 ka"), ("ev82", r"8.2 ka event (8.19--8.12 ka) $-$ pre-event (8.28--8.20 ka)"),
        ("fut585", r"SSP5-8.5 $-$ 0 ka"), ("fut245", r"SSP2-4.5 $-$ 0 ka")]
for j, (p, plab) in enumerate(PER3):
    L += [r"\midrule", r"\multicolumn{16}{@{}l}{" + plab + r"} \\", r"\addlinespace[1pt]"]
    for i, r in enumerate(REG):
        vals = [num(B.loc[(p, r, s), t], nd=2) for s in ("main", "alt") for t in TERMS]
        L.append(" & ".join([FULL[r]] + vals[:7] + [""] + vals[7:]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\endgroup"]
(OUT / "tab_s3_decomposition.tex").write_text("\n".join(L) + "\n")
print("S3 closure max", round(clos, 5))
