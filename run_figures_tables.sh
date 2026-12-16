#!/bin/bash
set -euo pipefail
export ET_FIG_TARGET=npj OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MPLBACKEND=Agg
W=$(pwd)
run() { local dir=$1; shift; echo "== $dir/$*"; ( cd "$W/$dir" && python3 "$@" ); }

run fig_si defnames.py                      # name table read by Suppl. Fig. 1-2, Suppl. Table 1, Suppl. Data 1
run fig_npjoverview plot_npjoverview.py     # Fig. 1
run fig_timingmaps plot_timingmaps.py       # Fig. 2
run fig_ens plot_ens.py                     # Fig. 3
run fig_ens plot_ens.py ssp245              # Suppl. Fig. 3
run fig_intext plot_intext.py               # Fig. 4
run fig_budget plot_budget.py               # Fig. 5
run fig_precedent plot_precedent.py ssp585  # Fig. 6
run fig_precedent plot_precedent.py ssp245  # Suppl. Fig. 8
run fig_multimodel plot_multimodel.py       # Fig. 7
run fig_si plot_regions.py                  # Suppl. Figs. 1 and 2
run fig_si plot_mechanism.py                # Suppl. Fig. 4
run fig_intext plot_intext_windows.py       # Suppl. Fig. 5
run fig_budget plot_budget_windows.py       # Suppl. Fig. 6
run fig_rangegrid plot_rangegrid.py         # Suppl. Fig. 7
run fig_mmbudget plot_mmbudget.py           # Suppl. Fig. 9
run fig_ev82maps plot_ev82maps.py           # Suppl. Fig. 10
run fig_ev82ens plot_ev82ens.py             # Suppl. Fig. 11
run fig_ev82budget plot_ev82budget.py       # Suppl. Fig. 12
run fig_mmrange plot_mmrange.py             # Suppl. Fig. 13
run fig_si make_si_tables.py                # Suppl. Tables 1-3
run tab_range make_range_table.py           # Suppl. Table 4
run multimodel make_mm_tables.py            # Suppl. Tables 5-7
run tab_ens export_supp_data.py             # Supplementary Data 1 and 2
run fig_npjoverview onset_temp_table.py     # seasonal temperature numbers quoted in the Discussion
echo "all done"
