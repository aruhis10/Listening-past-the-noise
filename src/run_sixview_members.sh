#!/bin/bash
cd ~/p4work/med/medhansh; P=~/p4work/.venv/bin/python; L=~/p4work/repo/logs
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
S4="(1108,3668,4258)"; S5="(1108,3668,4258,4874)"; S6="(1108,3668,4258,4874,5464)"
C="--data ../data --fv 32 --extra-mode append --n-jobs 3"
nohup $P -I run.py $C --strategy classrel --w-checked 1 --extra cache/teamF.joblib cache/teamT.joblib --models "ldaprop2.v6Tu,ldaprop2.v6Tust" \
  --param "ldaprop2.v6Tu:split=$S6" --param ldaprop2.v6Tu:lda_weights=uniform \
  --param "ldaprop2.v6Tust:split=$S6" --param ldaprop2.v6Tust:lda_weights=uniform --param ldaprop2.v6Tust:self_train=1 \
  --tag decoupled_T > $L/six_decT.log 2>&1 &
nohup $P -I run.py $C --strategy classrel --w-checked 1 --extra cache/teamF.joblib --models "ldaprop2.v4u,ldaprop2.v4ust" \
  --param "ldaprop2.v4u:split=$S4" --param ldaprop2.v4u:lda_weights=uniform \
  --param "ldaprop2.v4ust:split=$S4" --param ldaprop2.v4ust:lda_weights=uniform --param ldaprop2.v4ust:self_train=1 \
  --tag decoupled_v4 > $L/six_dec4.log 2>&1 &
nohup $P -I run.py $C --strategy noisy --extra cache/teamF.joblib cache/teamT.joblib --models "ldaprop2.v5T,ldaprop2.v6Tst" \
  --param "ldaprop2.v5T:split=$S5" --param "ldaprop2.v6Tst:split=$S6" --param ldaprop2.v6Tst:self_train=1 \
  --tag views_T > $L/six_viewsT.log 2>&1 &
nohup $P -I run.py $C --strategy noisy --extra cache/teamF.joblib --models "ldaprop2.st50,ldaprop2.st25" \
  --param "ldaprop2.st50:split=$S4" --param ldaprop2.st50:self_train=1 \
  --param "ldaprop2.st25:split=$S4" --param ldaprop2.st25:self_train=1 --param ldaprop2.st25:pseudo_frac=0.25 \
  --tag selftrain_v4 > $L/six_st4.log 2>&1 &
