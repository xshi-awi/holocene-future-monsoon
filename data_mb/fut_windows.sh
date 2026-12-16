#!/bin/bash
#SBATCH --job-name=mb_futw
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=mb_futw.%j.log
set -euo pipefail
module load cdo
D=${SLURM_SUBMIT_DIR:-$(pwd)}; M=$D/../data_ens/mon_echam; mkdir -p $D/fut_win
one() {
  local s=$1 y0=$2 f=$D/fut_win/${1}_${2}.nc files=""
  [ -s $f ] && return 0
  for y in $(seq $y0 $((y0 + 29))); do
    if [ $y -le 2014 ]; then files="$files $M/eh2pi_hist_$y.nc"; else files="$files $M/eh2pi_${s}_$y.nc"; fi
  done
  cdo -s -O ensmean $files $f.tmp && mv $f.tmp $f
}
export -f one; export D M
for s in ssp585 ssp245; do for y in $(seq 1960 10 2070); do echo $s $y; done; done | xargs -P 12 -n 2 bash -c 'one "$0" "$1"'
ls $D/fut_win | wc -l
OMP_NUM_THREADS=4 python3 mb_series.py fut
echo DONE
