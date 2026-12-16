#!/bin/bash
#SBATCH --job-name=mb_cent
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=mb_cent.%j.log
set -euo pipefail
module load cdo
D=${SLURM_SUBMIT_DIR:-$(pwd)}; mkdir -p $D/cent
E=${ET_HOLO_ECHAM_DIR:?set ET_HOLO_ECHAM_DIR}
BW=$D/../data/beta_wind
Q=${ET_STAGING:?set ET_STAGING}/mb/133_mergetime_echam
S=${ET_STAGING:?set ET_STAGING}/mb/cent; mkdir -p $S/split
LEV17=100000,92500,85000,70000,60000,50000,40000,30000,25000,20000,15000,10000,7000,5000,3000,2000,1000
split() {
  mkdir -p $S/split/$1
  [ -e $S/split/$1/.done ] && return 0
  cdo -s splityear $2 $S/split/$1/y && touch $S/split/$1/.done
}
export -f split; export S
printf "q $Q\nvo $E/138_mergetime_echam\nsd $BW/155_mergetime_echam\nlsp $BW/152_mergetime_echam\npr $E/aprt_mergetime.nc\nev $E/182_mergetime_echam\n" | xargs -P 6 -n 2 bash -c 'split "$0" "$1"'
ls $S/split/q | wc -l
cdo -s -f grb -setcode,129 $E/geosp.nc $S/geo1.grb
one_century() {
  local c=$1 t y last=$(( $1 == 9700 ? 9800 : $1 + 99 ))
  [ -s $D/cent/c$c.nc ] && return 0
  t=$(mktemp -d -p $S)
  printf " TYPE=70, CODE=131,132,133,134, LEVEL=$LEV17\n" > $t/nl
  for y in $(seq $c $last); do
    [ -s $S/split/q/y$y.grb ] || continue
    local n=$(cdo -s ntime $S/split/lsp/y$y.grb)
    cdo -s settaxis,${y}-01-16,12:00:00,1mon -duplicate,$n $S/geo1.grb $t/g.grb
    cdo -s merge $S/split/q/y$y.grb $S/split/vo/y$y.grb $S/split/sd/y$y.grb $S/split/lsp/y$y.grb $t/g.grb $t/m.grb
    cdo -s after $t/m.grb $t/p$y.grb < $t/nl
    rm -f $t/g.grb $t/m.grb
  done
  cdo -s -O mergetime $t/p*.grb $t/all.grb && cdo -s -f nc4 -t echam6 ymonmean $t/all.grb $t/pl.nc
  cdo -s -O mergetime $(for y in $(seq $c $last); do [ -s $S/split/pr/y$y.nc ] && echo $S/split/pr/y$y.nc; done) $t/pr.nc
  cdo -s -f nc4 ymonmean $t/pr.nc $t/prm.nc
  cdo -s -O mergetime $(for y in $(seq $c $last); do [ -s $S/split/ev/y$y.grb ] && echo $S/split/ev/y$y.grb; done) $t/ev.grb
  cdo -s -f nc4 -t echam6 ymonmean $t/ev.grb $t/evm.nc
  cdo -s -O -f nc4 -z zip_1 merge $t/pl.nc $t/prm.nc $t/evm.nc $D/cent/c$c.nc
  rm -rf $t
}
export -f one_century; export D LEV17
seq 1500 100 9700 | xargs -P 15 -I{} bash -c 'one_century {}'
ls $D/cent/*.nc | wc -l
echo DONE
