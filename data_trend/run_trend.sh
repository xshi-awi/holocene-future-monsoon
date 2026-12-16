#!/bin/bash
#SBATCH --job-name=trend
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --output=trend.%j.log
cd ${SLURM_SUBMIT_DIR}
export OMP_NUM_THREADS=4
set -e
date
[ -f summer_holo.npz ] || python3 summer_rain.py holo
date
python3 trends.py
date
