#!/bin/bash
#SBATCH --job-name=fmonthly
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=10G
#SBATCH --time=01:00:00
#SBATCH --output=forcing_monthly.%j.log
set -euo pipefail
module load cdo
cd ${SLURM_SUBMIT_DIR}
E=${ET_HOLO_ECHAM_DIR:?set ET_HOLO_ECHAM_DIR}
B=${ET_SSP_EXPDIR:?set ET_SSP_EXPDIR}
S=${ET_STAGING:?set ET_STAGING}/forcing_monthly_${SLURM_JOB_ID}; mkdir -p $S
O=forcing_monthly; mkdir -p $O
cdo -s gtc,0.5 -selname,var172 ../data_regdef/slm_t63.nc $S/land.nc

series() {
  cdo -s outputtab,year,month,value -fldmean -sellonlatbox,0,360,0,90 -ifthen $S/land.nc $1 > $O/t2m_nhland_$3.txt &
  cdo -s outputtab,year,month,value -fldmean -sellonlatbox,0,360,0,90 $1 > $O/t2m_nhall_$3.txt &
  cdo -s outputtab,year,month,value -fldmean -sellonlatbox,0,360,-90,0 -ifthen $S/land.nc $1 > $O/t2m_shland_$3.txt &
  cdo -s outputtab,year,month,value -fldmean -sellonlatbox,0,360,-90,0 $1 > $O/t2m_shall_$3.txt &
  cdo -s outputtab,year,month,value -fldmean -sellonlatbox,0,360,10,30 $2 > $O/ins_n1030_$3.txt &
  cdo -s outputtab,year,month,value -fldmean -sellonlatbox,0,360,-30,-10 $2 > $O/ins_s1030_$3.txt &
  wait
}

for x in eh2pi_hist eh2pi_ssp245 eh2pi_ssp585; do
  mkdir -p $S/$x
  ls $B/$x/outdata/echam/${x}_*.01_g3bim | xargs -P 8 -I{} sh -c 'cdo -s -f nc selcode,167,184 {} '$S/$x'/$(basename {}).nc'
  cdo -s cat $(ls $S/$x/*.nc) $S/$x.nc
  cdo -s selcode,167 $S/$x.nc $S/${x}_167.nc
  cdo -s selcode,184 $S/$x.nc $S/${x}_184.nc
  series $S/${x}_167.nc $S/${x}_184.nc ${x#eh2pi_}
done
series $E/167_mergetime_g3bim $E/184_mergetime_echam holo
wc -l $O/*.txt
