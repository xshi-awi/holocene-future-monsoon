#!/bin/bash
#SBATCH --job-name=ens_smon
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=ens_smon.%j.log
set -euo pipefail
module load cdo
D=${SLURM_SUBMIT_DIR:-$(pwd)}; mkdir -p $D/mon_echam
B=${ET_SSP_EXPDIR:?set ET_SSP_EXPDIR}
S=${ET_STAGING:?set ET_STAGING}/ens_smon; mkdir -p $S
LEV17=100000,92500,85000,70000,60000,50000,40000,30000,25000,20000,15000,10000,7000,5000,3000,2000,1000
one_year() {
  local x=$1 y=$2 t m e d
  [ -s $D/mon_echam/${x}_${y}.nc ] && return 0
  t=$(mktemp -d -p $S)
  for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    e=$B/$x/outdata/echam/${x}_${y}${m}.01_echam; d=$B/$x/outdata/echam/${x}_${y}${m}.01_echamday
    cdo -s -selcode,129,130,133,138,152,155 $e $t/s
    cdo -s monmean $t/s $t/sm
    printf " TYPE=70, CODE=130,131,132,133,134, LEVEL=$LEV17\n" > $t/nl
    cdo -s after $t/sm $t/p < $t/nl
    cdo -s -monmean -selcode,142,143,182 $d $t/pe
    cdo -s -f nc4 -t echam6 merge $t/p $t/pe $t/m_$m.nc
    rm -f $t/s $t/sm $t/p $t/pe
  done
  cdo -s -f nc4 -z zip_1 mergetime $t/m_*.nc $t/y.nc && mv $t/y.nc $D/mon_echam/${x}_${y}.nc
  rm -rf $t
}
export -f one_year; export B D S LEV17
YH=${YH:-"1953 2014"}; YF=${YF:-"2015 2099"}
{ for y in $(seq $YH); do echo eh2pi_hist $y; done
  for s in ssp585 ssp245; do for y in $(seq $YF); do echo eh2pi_$s $y; done; done; } | xargs -P ${SLURM_CPUS_PER_TASK:-8} -n 2 bash -c 'one_year "$0" "$1"'
ls $D/mon_echam/*.nc | wc -l
echo DONE
