#!/bin/bash
cd "$(dirname "$0")"; mkdir -p log; : > log/mbclim_jobs.txt
while read -r m exps; do
  [ -z "$m" ] && continue
  j=$(sbatch --parsable --job-name="mb_${m:0:6}" run_mbclim.sh "$m" $exps)
  echo "$m $exps $j" >> log/mbclim_jobs.txt
done <<LIST
AWI-ESM-1-1-LR midHolocene piControl
AWI-ESM-1-REcoM piControl historical ssp585
CESM2 midHolocene piControl historical ssp585
FGOALS-f3-L midHolocene piControl historical ssp585
GISS-E2-1-G midHolocene piControl historical ssp585
INM-CM4-8 midHolocene piControl historical ssp585
IPSL-CM6A-LR midHolocene piControl historical ssp585
MIROC-ES2L piControl historical ssp585
MPI-ESM1-2-LR midHolocene piControl historical ssp585
MRI-ESM2-0 midHolocene piControl historical ssp585
NESM3 midHolocene piControl historical ssp585
NorESM1-F midHolocene piControl
LIST
cat log/mbclim_jobs.txt
