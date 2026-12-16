#!/bin/bash
#SBATCH --job-name=ssp_convert
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=ssp_convert.%j.log
set -euo pipefail
module load cdo
D=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}; OUT=$D/ssp; mkdir -p $OUT
B=${ET_SSP_EXPDIR:?set ET_SSP_EXPDIR}
EXPR='aprt=((var142>=1.90259e-8)?var142:0.0)*86400.0+((var143>=1.90259e-8)?var143:0.0)*86400.0'
conv() {
  local x=$1 y=$2 f=$OUT/aprt_${1}_${2}.nc
  [ -s $f ] && return 0
  local tmp=$(mktemp -d -p ${ET_STAGING:?set ET_STAGING})
  local files=$(ls $B/$x/outdata/echam/${x}_${y}??.01_echamday)
  cdo -s -f nc4 -mergetime $(for m in $files; do echo "-expr,$EXPR -selcode,142,143 $m"; done) $tmp/a.nc
  if [ "$x$y" = "eh2pi_hist1951" ]; then
    cdo -s -f nc4 -expr,$EXPR -seltimestep,1 -selcode,142,143 $B/$x/outdata/echam/${x}_195101.01_echam $tmp/d1.nc
    cdo -s -f nc4 -mergetime $tmp/d1.nc -seltimestep,2/365 $tmp/a.nc $tmp/b.nc && mv $tmp/b.nc $tmp/a.nc
  fi
  cdo -s -f nc4 -z zip_1 -setattribute,aprt@units=mm/day,aprt@long_name=total_precipitation_aprc_plus_aprl $tmp/a.nc $f
  rm -rf $tmp
}
export -f conv; export B OUT EXPR
{ for y in $(seq 1951 2014); do echo eh2pi_hist $y; done
  for s in ssp245 ssp585; do for y in $(seq 2015 2100); do echo eh2pi_$s $y; done; done; } | xargs -P 8 -n 2 bash -c 'conv "$0" "$1"'
ls $OUT/*.nc | wc -l
for x in eh2pi_hist eh2pi_ssp245 eh2pi_ssp585; do for f in $OUT/aprt_${x}_*.nc; do echo "$(basename $f) $(cdo -s ntime $f)"; done; done | awk '{print $2}' | sort | uniq -c
echo DONE
