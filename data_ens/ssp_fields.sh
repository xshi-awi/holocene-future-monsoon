#!/bin/bash
#SBATCH --job-name=ens_sspf
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=ens_sspf.%j.log
set -euo pipefail
module load cdo
D=${SLURM_SUBMIT_DIR:-$(pwd)}; mkdir -p $D/mon
B=${ET_SSP_EXPDIR:?set ET_SSP_EXPDIR}
S=${ET_STAGING:?set ET_STAGING}/ens_sspf; mkdir -p $S
LEV17=100000,92500,85000,70000,60000,50000,40000,30000,25000,20000,15000,10000,7000,5000,3000,2000,1000
one_month() {
  local x=$1 ym=$2 t=$3 s e d n
  s=$B/$x/outdata/echam/${x}_${ym}.01_spim; e=$B/$x/outdata/echam/${x}_${ym}.01_echam; d=$B/$x/outdata/echam/${x}_${ym}.01_echamday
  n=$(cdo -s ntime $s)
  cdo -s -seltimestep,1 -selcode,129 $e $t/g1
  cdo -s settaxis,${ym:0:4}-${ym:4:2}-01,23:52:00,1day -duplicate,$n $t/g1 $t/gn
  cdo -s merge $s $t/gn $t/sg
  cdo -s monmean $t/sg $t/sgm
  printf " TYPE=70, CODE=130,131,132,134, LEVEL=$LEV17\n" > $t/nl_m
  cdo -s after $t/sgm $t/pm < $t/nl_m
  cdo -s -selcode,129,133,152 $e $t/eq
  cdo -s monmean $t/eq $t/eqm
  printf " TYPE=70, CODE=133, LEVEL=$LEV17\n" > $t/nl_mq
  cdo -s after $t/eqm $t/pmq < $t/nl_mq
  cdo -s -monmean -selcode,142,143,182 $d $t/pe
  cdo -s -f nc4 -t echam6 merge $t/pm $t/pmq $t/pe $t/mon_$ym.nc
  rm -f $t/g1 $t/gn $t/sg $t/sgm $t/pm $t/eq $t/eqm $t/pmq $t/pe
}
one_year() {
  local x=$1 y=$2 t
  [ -s $D/mon/${x}_${y}.nc ] && return 0
  t=$(mktemp -d -p $S)
  for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    [ -e $B/$x/outdata/echam/${x}_${y}${m}.01_spim ] && one_month $x $y$m $t
  done
  cdo -s -f nc4 -z zip_1 mergetime $t/mon_*.nc $t/my.nc && mv $t/my.nc $D/mon/${x}_${y}.nc
  rm -rf $t
}
export -f one_month one_year; export B D S LEV17
if [ "${1:-}" = "test" ]; then
  t=$(mktemp -d -p $S); time one_month eh2pi_hist 195107 $t
  cdo sinfon $t/mon_195107.nc | head -14
  echo "ps global mean:"
  cdo -s outputf,%.1f -fldmean -selcode,134 $t/mon_195107.nc
  echo $t; exit 0
fi
{ for y in $(seq 1951 2014); do echo eh2pi_hist $y; done
  for s in ssp585 ssp245; do for y in $(seq 2015 2100); do echo eh2pi_$s $y; done; done; } | xargs -P ${SLURM_CPUS_PER_TASK:-8} -n 2 bash -c 'one_year "$0" "$1"'
ls $D/mon/*.nc | wc -l
echo DONE
