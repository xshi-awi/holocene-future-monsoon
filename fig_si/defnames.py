#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent

NAMES = {
 ("SAS", "exist_regdef"): ("NM16", None),
 ("SAS", "M18_sens"): ("M18 (var.)", "exist_regdef"),
 ("SAS", "SA14"): ("SA14", None),
 ("SAS", "WL02"): ("WL02", None),
 ("SAS", "KU06"): ("KU06", None),
 ("SAS", "AS88"): ("AS88", None),
 ("SAS", "MR14"): ("MR14", None),
 ("SAS", "B17"): ("B17", None),
 ("SAS", "exist_R4_sens"): ("B17 (var.)", "B17"),
 ("SAS", "exist_R1_sens"): ("NM16 (var.)", "exist_regdef"),
 ("SAS", "exist_R2_sens"): ("SA14 (var.)", "SA14"),
 ("SAS", "exist_R3_sens"): ("ZW08 (var.)", "WL02"),
 ("SAS", "AS88_abs_sens"): ("AS88 (var. 1)", "AS88"),
 ("SAS", "AS88_rel_sens"): ("AS88 (var. 2)", "AS88"),
 ("EAS", "exist_regdef"): ("WL02", None),
 ("EAS", "KU06"): ("KU06", None),
 ("EAS", "KU06jp_sens"): ("KU06 (var.)", "KU06"),
 ("EAS", "Kong17"): ("KON17", None),
 ("EAS", "Kong17pre_sens"): ("KON17 (var. 1)", "Kong17"),
 ("EAS", "Kong17yr_sens"): ("KON17 (var. 2)", "Kong17"),
 ("EAS", "exist_R1"): ("NM16", None),
 ("EAS", "LM01_land_sens"): ("LM01 (var.)", "exist_R1"),
 ("EAS", "exist_R2"): ("SA14", None),
 ("EAS", "SA14_land_sens"): ("SA14 (var.)", "exist_R2"),
 ("EAS", "exist_R3_sens"): ("ZW08 (var.)", "exist_regdef"),
 ("EAS", "exist_R4"): ("B17", None),
 ("WNP", "exist_regdef"): ("WL02", None),
 ("WNP", "KU06_WW"): ("KU06", None),
 ("WNP", "LM01_WW"): ("LM01", None),
 ("WNP", "SA14_WW"): ("SA14", None),
 ("WNP", "DUN16_WW"): ("DUN16", None),
 ("WNP", "B17_WW"): ("B17", None),
 ("WNP", "exist_R1_sens"): ("NM16 (var.)", "LM01_WW"),
 ("WNP", "exist_R2_sens"): ("SA14 (var.)", "SA14_WW"),
 ("WNP", "exist_R3_sens"): ("ZW08 (var.)", "exist_regdef"),
 ("WNP", "exist_R4_sens"): ("B17 (var.)", "B17_WW"),
 ("NAF", "exist_regdef"): ("SHI25", None),
 ("NAF", "exist_regdef_VEwin_sens"): ("SHI25 (var. 1)", "exist_regdef"),
 ("NAF", "exist_regdef_ruleP_sens"): ("SHI25 (var. 2)", "exist_regdef"),
 ("NAF", "exist_regdef_lat0ka_sens"): ("SHI25 (var. 3)", "exist_regdef"),
 ("NAF", "exist_regdef_lat1550_sens"): ("SHI25 (var. 4)", "exist_regdef"),
 ("NAF", "exist_regdef_latmov_sens"): ("SHI25 (var. 5)", "exist_regdef"),
 ("NAF", "exist_R1"): ("NM16", None),
 ("NAF", "exist_R2"): ("SA14", None),
 ("NAF", "exist_R3"): ("ZW08", None),
 ("NAF", "exist_R4"): ("B17", None),
 ("NAF", "FL06"): ("FL06", None),
 ("NAF", "FL06_land_sens"): ("FL06 (var.)", "FL06"),
 ("NAF", "SJ10"): ("SJ03", None),
 ("NAF", "SJ15_sens"): ("SJ03 (var.)", "SJ10"),
 ("NAF", "LeB02"): ("LEB02", None),
 ("NAF", "Dunning16"): ("DUN16", None),
 ("NAF", "Dunning16_dom_sens"): ("DUN16 (var.)", "Dunning16"),
 ("NAF", "JM25"): ("JM25", None),
 ("NAF", "LM01grid_sens"): ("LM01 (var.)", "JM25"),
 ("NAF", "Marteau09"): ("MAR09", None),
 ("NAF", "Marteau09_rel_sens"): ("MAR09 (var.)", "Marteau09"),
 ("NAF", "Sivakumar88"): ("SIV88", None),
 ("NAF", "Sivakumar88_rel_sens"): ("SIV88 (var.)", "Sivakumar88"),
 ("NAM", "exist_regdef"): ("DUN16", None),
 ("NAM", "exist_R1"): ("NM16 (var.)", "lm01_core"),
 ("NAM", "exist_R2"): ("SA14 (var. 1)", "sa14_core"),
 ("NAM", "exist_R3"): ("ZW08", None),
 ("NAM", "exist_R4"): ("B17", None),
 ("NAM", "lm01_core"): ("LM01", None),
 ("NAM", "sa14_core"): ("SA14", None),
 ("NAM", "sa14_box_sens"): ("SA14 (var. 2)", "sa14_core"),
 ("NAM", "grantz07_core"): ("GRA07", None),
 ("NAM", "grantz07_JAS_sens"): ("GRA07 (var.)", "grantz07_core"),
 ("NAM", "a12_core"): ("ARI12", None),
 ("NAM", "gf21"): ("GF21", None),
 ("NAM", "gf21_core_sens"): ("GF21 (var.)", "gf21"),
 ("NAM", "g13_eq"): ("GEI13", None),
 ("NAM", "g13_orig_sens"): ("GEI13 (var. 1)", "g13_eq"),
 ("NAM", "g13_gf21yr_sens"): ("GEI13 (var. 2)", "g13_eq"),
 ("NAM", "higgins99_sw_eq"): ("HIG99", None),
 ("NAM", "higgins99_sw_orig_sens"): ("HIG99 (var. 1)", "higgins99_sw_eq"),
 ("NAM", "higgins99_sw_mov_sens"): ("HIG99 (var. 2)", "higgins99_sw_eq"),
 ("NAM", "higgins99_nw_eq_sens"): ("HIG99 (var. 3)", "higgins99_sw_eq"),
 ("NAM", "higgins99_nw_orig_sens"): ("HIG99 (var. 4)", "higgins99_sw_eq"),
 ("SAM", "exist_regdef"): ("LM01", None),
 ("SAM", "exist_R1"): ("NM16", None),
 ("SAM", "exist_R2"): ("SA14", None),
 ("SAM", "exist_R3"): ("ZW08", None),
 ("SAM", "exist_R4"): ("B17", None),
 ("SAM", "LM07"): ("LM07", None),
 ("SAM", "LM07_dom_sens"): ("LM07 (var.)", "LM07"),
 ("SAM", "B17"): ("B17D", None),
 ("SAM", "B17_dom_sens"): ("B17D (var.)", "B17"),
 ("SAM", "GAN04P"): ("GAN04P", None),
 ("SAM", "GAN04P_abs_sens"): ("GAN04P (var. 1)", "GAN04P"),
 ("SAM", "GAN04P_mov_sens"): ("GAN04P (var. 2)", "GAN04P"),
 ("SAM", "MAR01"): ("MAR01", None),
 ("SAM", "MAR01_abs_sens"): ("MAR01 (var. 1)", "MAR01"),
 ("SAM", "MAR01_mov_sens"): ("MAR01 (var. 2)", "MAR01"),
 ("SAM", "NFR11"): ("NFR11", None),
 ("SAM", "NFR11_mov_sens"): ("NFR11 (var.)", "NFR11"),
 ("SAF", "exist_regdef"): ("DUN16", None),
 ("SAF", "exist_R1"): ("NM16", None),
 ("SAF", "exist_R2"): ("SA14", None),
 ("SAF", "exist_R3"): ("ZW08", None),
 ("SAF", "exist_R4"): ("B17", None),
 ("SAF", "ROF20"): ("ROF20", None),
 ("SAF", "TAD05eq"): ("TAD05", None),
 ("SAF", "TAD05raw_sens"): ("TAD05 (var. 1)", "TAD05eq"),
 ("SAF", "TAD05rel_sens"): ("TAD05 (var. 2)", "TAD05eq"),
 ("SAF", "TAD05eq_SAZW_sens"): ("TAD05 (var. 3)", "TAD05eq"),
 ("SAF", "FRAC15_sens"): ("SWS08 (var.)", "ROF20"),
 ("SAF", "LM01land_sens"): ("LM01 (var.)", "exist_R1"),
 ("AUS", "exist_regdef"): ("LM01", None),
 ("AUS", "exist_R1_sens"): ("NM16 (var.)", "exist_regdef"),
 ("AUS", "exist_R2"): ("SA14", None),
 ("AUS", "exist_R3"): ("ZW08", None),
 ("AUS", "exist_R4"): ("B17", None),
 ("AUS", "SWS08"): ("SWS08", None),
 ("AUS", "SWS08_amean_sens"): ("SWS08 (var.)", "SWS08"),
 ("AUS", "LO07eq"): ("LO07", None),
 ("AUS", "LO07_50mm_sens"): ("LO07 (var.)", "LO07eq"),
}


def name(r, d):
    return NAMES[(r, d)][0]


def role(r, d):
    if d == "exist_regdef":
        return "region-specific"
    p = NAMES[(r, d)][1]
    return "main" if p is None else "variant of " + name(r, p)


def table():
    M = pd.read_csv(ROOT / "tab_ens/members.csv")
    U = M[["region", "defn", "family", "vote"]].drop_duplicates()
    rows = []
    for _, u in U.iterrows():
        k = (u.region, u.defn)
        assert k in NAMES, k
        nm, par = NAMES[k]
        is_var = par is not None
        assert is_var == (not bool(u.vote)), (k, u.vote)
        assert is_var == ("(var." in nm), k
        if is_var:
            assert (u.region, par) in NAMES and NAMES[(u.region, par)][1] is None, k
        rows.append(dict(region=u.region, code=u.defn, name=nm, type=u.family, votes=bool(u.vote), role=role(*k)))
    T = pd.DataFrame(rows)
    assert len(T) == len(NAMES) == 118, (len(T), len(NAMES))
    dup = T[T.duplicated(["region", "name"], keep=False)]
    assert dup.empty, dup
    return T


if __name__ == "__main__":
    T = table()
    T.to_csv(HERE / "defnames.csv", index=False)
    print(T.role.str.split().str[0].value_counts().to_dict(), "written", HERE / "defnames.csv")
