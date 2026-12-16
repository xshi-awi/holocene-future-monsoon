#!/bin/bash
#SBATCH --job-name=tglob_ssp
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=tglob_ssp.%j.log
set -euo pipefail
module load cdo
D=${SLURM_SUBMIT_DIR:-$(pwd)}
B=${ET_SSP_EXPDIR:?set ET_SSP_EXPDIR}
tg() {
  echo "$2 $(cdo -s outputf,%.4f -fldmean -timmean -selcode,167 -mergetime $(ls $B/$1/outdata/echam/${1}_${2}??.01_echamday))"
}
export -f tg; export B
for x in eh2pi_hist eh2pi_ssp245 eh2pi_ssp585; do
  if [ $x = eh2pi_hist ]; then ys=$(seq 1951 2014); else ys=$(seq 2015 2100); fi
  for y in $ys; do echo $x $y; done | xargs -P ${SLURM_CPUS_PER_TASK:-8} -n 2 bash -c 'tg "$0" "$1"' | sort -n > $D/tglob_${x}.txt
done
echo DONE
