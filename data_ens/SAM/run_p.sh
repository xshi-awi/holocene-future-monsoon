#!/bin/bash
#SBATCH --job-name=sam_p
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=sam_p.%j.log
export OMP_NUM_THREADS=4
cd ${SLURM_SUBMIT_DIR}
python3 sam_p.py ${@:-holo}
