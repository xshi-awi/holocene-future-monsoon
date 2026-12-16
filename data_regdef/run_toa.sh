#!/bin/bash
#SBATCH --job-name=toa_glob
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=toa_glob.%j.log
module load cdo
cd ${SLURM_SUBMIT_DIR}
cdo -s outputtab,date,value -fldmean ${ET_HOLO_ECHAM_DIR:?set ET_HOLO_ECHAM_DIR}/184_mergetime_echam > toa_global_monthly_holo.txt
wc -l toa_global_monthly_holo.txt
