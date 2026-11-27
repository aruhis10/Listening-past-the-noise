#!/bin/bash
# For each v4ust seed: 5-fold CV (if not done yet), then --full-only refit on all 620 checked clips (adds tst_full).
# Folds fixed at 42; runs 6 seeds in parallel, 2 threads each.
cd ~/p4work/med/medhansh; L=~/p4work/repo/logs
one() {
  s=$1; P=~/p4work/.venv/bin/python; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
  S4="(1108,3668,4258)"
  A="--data ../data --fv 32 --extra-mode append --n-jobs 2 --fold-seed 42 --strategy classrel --w-checked 1 --extra cache/teamF.joblib --models ldaprop2.v4ust --param ldaprop2.v4ust:split=$S4 --param ldaprop2.v4ust:lda_weights=uniform --param ldaprop2.v4ust:self_train=1 --seed $s"
  if [ $s = 42 ]; then t=decoupled_v4; else t=bag_v4ust_s$s; fi
  [ -f artifacts/$t.joblib ] || $P -I run.py $A --tag $t > $L/bag_s$s.log 2>&1
  $P -I run.py $A --tag $t --full-only > $L/full_s$s.log 2>&1
  echo "seed $s done $(date +%T)"
}
export -f one; export L
printf "%s\n" 5 6 7 8 42 1 2 3 4 | xargs -P 6 -I{} bash -c 'one {}'
touch ~/p4work/repo/logs/FULL_BAG_DONE
