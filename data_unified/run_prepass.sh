#!/bin/bash
#SBATCH --job-name=prepass
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=prepass.%j.log
cd ${SLURM_SUBMIT_DIR}
python3 prepass.py
