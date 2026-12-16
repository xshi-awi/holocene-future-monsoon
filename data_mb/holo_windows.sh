#!/bin/bash
#SBATCH --job-name=mb_holo
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=mb_holo.%j.log
set -euo pipefail
module load cdo
D=${SLURM_SUBMIT_DIR:-$(pwd)}; mkdir -p $D/win
E=${ET_HOLO_ECHAM_DIR:?set ET_HOLO_ECHAM_DIR}
BW=$D/../data/beta_wind
Q=${ET_STAGING:?set ET_STAGING}/mb/133_mergetime_echam
S=${ET_STAGING:?set ET_STAGING}/mb/work; mkdir -p $S
LEV17=100000,92500,85000,70000,60000,50000,40000,30000,25000,20000,15000,10000,7000,5000,3000,2000,1000
declare -A WIN=( [ka75]=2150/2250 [ka0]=9701/9800 [ka80]=1750/1850 [pre82]=1520/1600 [ev82]=1610/1680 )
WLIST=${WLIST:-"ka75 ka0"}
geo() {
  local w=$1 n
  n=$(cdo -s ntime $S/${w}_152.grb)
  cdo -s -f grb -setcode,129 $E/geosp.nc $S/geo1.grb 2>/dev/null || cdo -s -f grb -setcode,129 -setname,var129 $E/geosp.nc $S/geo1.grb
  cdo -s -settaxis,${WIN[$w]%%/*}-01-16,23:52:00,1mon -duplicate,$n $S/geo1.grb $S/${w}_geo.grb
}
step_uv() {
  for w in $WLIST; do
    y=${WIN[$w]}
    ( cdo -s selyear,$y $E/130_mergetime_echam $S/${w}_130.grb ) & ( cdo -s selyear,$y $E/138_mergetime_echam $S/${w}_138.grb ) &
    ( cdo -s selyear,$y $BW/155_mergetime_echam $S/${w}_155.grb ) & ( cdo -s selyear,$y $BW/152_mergetime_echam $S/${w}_152.grb ) &
    wait
    for f in 130 138 155 152; do echo "$w $f $(cdo -s ntime $S/${w}_$f.grb)"; done
    geo $w
    cdo -s merge $S/${w}_130.grb $S/${w}_138.grb $S/${w}_155.grb $S/${w}_152.grb $S/${w}_geo.grb $S/${w}_all.grb
    printf " TYPE=70, CODE=130,131,132,134,156, LEVEL=$LEV17\n" > $S/nl_uv
    cdo -s after $S/${w}_all.grb $S/${w}_pl.grb < $S/nl_uv
    cdo -s -f nc4 -z zip_1 -t echam6 ymonmean $S/${w}_pl.grb $D/win/${w}_pl.nc
    for c in 167 169 176 177 178 182 184 185 186 187 188; do cdo -s -f nc4 -t echam6 ymonmean -selyear,$y $E/${c}_mergetime_echam $S/${w}_2d_$c.nc & done
    cdo -s -f nc4 -t echam6 ymonmean -selyear,$y $E/134_mergetime_g3bim $S/${w}_2d_134.nc &
    cdo -s -f nc4 ymonmean -selyear,$y $E/aprt_mergetime.nc $S/${w}_2d_aprt.nc &
    cdo -s -f nc4 ymonmean -selyear,$y $E/pe_mergetime.nc $S/${w}_2d_pe.nc &
    wait
    cdo -s -O -f nc4 -z zip_1 merge $S/${w}_2d_*.nc $D/win/${w}_2d.nc
    rm -f $S/${w}_130.grb $S/${w}_138.grb $S/${w}_155.grb $S/${w}_all.grb $S/${w}_pl.grb $S/${w}_2d_*.nc
    echo "$w uv done"
  done
}
step_q() {
  [ -s $Q ] || { echo "tape file not on scratch yet: $Q"; exit 1; }
  for w in $WLIST; do
    y=${WIN[$w]}
    [ -s $S/${w}_152.grb ] || cdo -s selyear,$y $BW/152_mergetime_echam $S/${w}_152.grb
    [ -s $S/${w}_geo.grb ] || geo $w
    cdo -s selyear,$y $Q $S/${w}_133.grb
    echo "$w 133 $(cdo -s ntime $S/${w}_133.grb)"
    cdo -s merge $S/${w}_133.grb $S/${w}_152.grb $S/${w}_geo.grb $S/${w}_qall.grb
    printf " TYPE=70, CODE=133, LEVEL=$LEV17\n" > $S/nl_q
    cdo -s after $S/${w}_qall.grb $S/${w}_qpl.grb < $S/nl_q
    cdo -s -f nc4 -z zip_1 -t echam6 ymonmean $S/${w}_qpl.grb $D/win/${w}_q.nc
    rm -f $S/${w}_133.grb $S/${w}_qall.grb $S/${w}_qpl.grb
    echo "$w q done"
  done
}
case "${1:-uv}" in uv) step_uv ;; q) step_q ;; esac
ls -la $D/win
echo DONE
