#!/bin/bash
#SBATCH --job-name=regdef_ext
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --output=regdef_ext.%j.log
cd ${SLURM_SUBMIT_DIR}
python3 extract.py "$@"
