#!/bin/bash
#SBATCH --job-name=make_aprt
#SBATCH --partition=shared
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=make_aprt.%j.log

set -e
d=${SLURM_SUBMIT_DIR}/../data
cd $d

for i in 1 2 3 4 5 6 7 8 9; do
  if [ ! -s aprt_${i}_daily.nc ]; then
    echo "$(date +%T) chunk $i add..."
    cdo -O -w chname,aprc,aprt -add aprc_${i}_daily.nc aprl_${i}_daily.nc aprt_${i}_daily.nc
  fi
done

echo "$(date +%T) mergetime..."
cdo -O -w mergetime aprt_1_daily.nc aprt_2_daily.nc aprt_3_daily.nc aprt_4_daily.nc \
  aprt_5_daily.nc aprt_6_daily.nc aprt_7_daily.nc aprt_8_daily.nc aprt_9_daily.nc aprt_daily_1500-9800.nc

echo "$(date +%T) verify..."
n=$(cdo -s ntime aprt_daily_1500-9800.nc)
echo "ntime=$n (expect 3031513)"
if [ "$n" = "3031513" ]; then
  rm -f aprt_[1-9]_daily.nc
  echo "chunks removed, DONE"
else
  echo "MISMATCH - chunks kept"
  exit 1
fi
