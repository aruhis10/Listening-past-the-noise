# Tree ladder, run sequentially (each rung adds one change). Logs to arena/clean/logs/<tag>.log
cd "$(dirname "$0")/../.." ; mkdir -p arena/clean/logs
run() { tag=$1; shift; .venv/Scripts/python.exe -u arena/clean/cv.py $tag "$@" > arena/clean/logs/$tag.log 2>&1; grep rounds arena/clean/logs/$tag.log; }
run R1_lgb_wc3   wc=3  rounds=300,600
run R2_feat      wc=10 rounds=300,600 groups=base+mod+bw pad=repeat
run R3_rel       wc=10 rounds=300,600 groups=base+mod+bw pad=repeat rel=1
run R3_soft      wc=10 rounds=300,600 groups=base+mod+bw pad=repeat noise=1
