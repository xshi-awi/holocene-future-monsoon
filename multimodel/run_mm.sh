#!/bin/bash
#SBATCH --job-name=mm
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=log/mm.%j.log
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4
if [ "$1" = ref ]; then shift; for k in "$@"; do python3 -W ignore mm_pass.py ref "$k" || exit 1; done
else python3 -W ignore mm_pass.py "$@"; fi
