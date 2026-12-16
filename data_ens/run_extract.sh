#!/bin/bash
#SBATCH --job-name=ens_ext
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=ens_ext.%j.log
cd ${SLURM_SUBMIT_DIR}
python3 extract_boxes.py "$@"
