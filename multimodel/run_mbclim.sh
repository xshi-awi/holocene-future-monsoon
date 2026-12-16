#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=log/mbclim.%j.log
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
python3 mb_clim.py "$@"
