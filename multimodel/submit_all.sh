#!/bin/bash
cd "$(dirname "$0")"; mkdir -p log
REF=$(sbatch --parsable run_mm.sh ref MPI-ESM1-2-LR IPSL-CM6A-LR CESM2 MRI-ESM2-0 INM-CM4-8 AWI-ESM-1-REcoM)
echo "ref $REF" > log/jobs.txt
while read -r k e a b; do
  [ -z "$k" ] && continue
  [ -f "out/rows_${k}_${e}_${a}-${b}.csv" ] && continue
  dep="--dependency=afterok:$REF"; [ "$k" = AWI-ESM-1-1-LR ] && dep=""
  j=$(sbatch --parsable $dep --job-name="mm_${k:0:4}_$e" run_mm.sh run "$k" "$e" "$a" "$b")
  echo "$k $e $a $b $j" >> log/jobs.txt
done <<LIST
MPI-ESM1-2-LR mh 1001 1500
MPI-ESM1-2-LR pi 1850 2849
MPI-ESM1-2-LR hs 1851 2099
IPSL-CM6A-LR mh 1850 2399
IPSL-CM6A-LR pi 1850 2849
IPSL-CM6A-LR pi 2850 3849
IPSL-CM6A-LR hs 1851 2099
CESM2 mh 1 350
CESM2 mh 351 700
CESM2 pi 1 400
CESM2 pi 401 800
CESM2 pi 801 1200
CESM2 hs 1851 2099
MRI-ESM2-0 mh 1951 2150
MRI-ESM2-0 pi 1850 2049
MRI-ESM2-0 hs 1851 2099
INM-CM4-8 mh 1880 2079
INM-CM4-8 pi 1850 2380
INM-CM4-8 hs 1851 2099
AWI-ESM-1-1-LR mh 3106 3205
AWI-ESM-1-1-LR pi 1855 1954
AWI-ESM-1-REcoM pi 2686 2936
AWI-ESM-1-REcoM hs 1851 2099
LIST
cat log/jobs.txt
