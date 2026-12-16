#!/bin/bash
#SBATCH --job-name=forcing
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=6G
#SBATCH --time=00:40:00
#SBATCH --output=forcing.%j.log
set -euo pipefail
module load cdo
cd ${SLURM_SUBMIT_DIR}
E=${ET_HOLO_ECHAM_DIR:?set ET_HOLO_ECHAM_DIR}
cdo -s outputtab,year,value -yearmean -fldmean -sellonlatbox,0,360,10,30 -selmon,6,7,8 $E/184_mergetime_echam > forcing_insNH_JJA.txt &
cdo -s outputtab,year,value -yearmean -fldmean -sellonlatbox,0,360,-30,-10 -selmon,12,1,2 $E/184_mergetime_echam > forcing_insSH_DJF.txt &
cdo -s outputtab,year,value -yearmean -fldmean $E/167_mergetime_g3bim > forcing_tglob_holo.txt &
wait
wc -l forcing_*.txt
