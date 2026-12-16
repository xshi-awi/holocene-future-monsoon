#!/bin/bash
#SBATCH --job-name=fused
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=04:00:00
#SBATCH --output=fused.%j.log
cd ${SLURM_SUBMIT_DIR}
export OMP_NUM_THREADS=2
python3 fused_pass.py "$@"
