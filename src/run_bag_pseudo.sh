#!/bin/bash
# Seed bag of v4ust (outer folds fixed at 42) + pseudo-label runs seeded by pk07's confident test predictions.
cd ~/p4work/med/medhansh; P=~/p4work/.venv/bin/python; L=~/p4work/repo/logs
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
S4="(1108,3668,4258)"; S6="(1108,3668,4258,4874,5464)"
C="--data ../data --fv 32 --extra-mode append --n-jobs 3 --fold-seed 42"
V4U="--strategy classrel --w-checked 1 --extra cache/teamF.joblib --models ldaprop2.v4ust --param ldaprop2.v4ust:split=$S4 --param ldaprop2.v4ust:lda_weights=uniform --param ldaprop2.v4ust:self_train=1"
for s in 1 2 3; do
  $P -I run.py $C $V4U --seed $s --tag bag_v4ust_s$s > $L/bag_s$s.log 2>&1 &
done
$P -I run.py $C $V4U --pseudo-from pk07pseudo --pseudo-thr 0.7 --tag pl_v4ust > $L/pl_v4ust.log 2>&1 &
wait
$P -I run.py $C --strategy noisy --extra cache/teamF.joblib cache/teamT.joblib --models ldaprop2.v6Tst \
  --param "ldaprop2.v6Tst:split=$S6" --param ldaprop2.v6Tst:self_train=1 \
  --pseudo-from pk07pseudo --pseudo-thr 0.7 --tag pl_v6Tst > $L/pl_v6Tst.log 2>&1
