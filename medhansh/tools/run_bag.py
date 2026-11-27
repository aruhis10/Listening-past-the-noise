"""Run run.py once per model seed on fixed folds (fold seed 42), several runs in parallel.

A single seed of the propagation models moves the out-of-fold score by up to about 0.006
(the seed changes the inner CV that estimates the class-precision seed weights), so model
changes are compared as seed bags. Tags are <prefix>_s<seed>; logs go to logs/<tag>.log.

    python -I tools/run_bag.py --prefix skm_v5 --seeds 42 1 2 3 4 -- --data data --strategy classrel ...
"""
import argparse
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2, 3, 4])
ap.add_argument("--jobs", type=int, default=6, help="runs at the same time")
ap.add_argument("--threads", type=int, default=3, help="BLAS threads and n_jobs per run")
ap.add_argument("run_args", nargs=argparse.REMAINDER)
a = ap.parse_args()
args = a.run_args[1:] if a.run_args[:1] == ["--"] else a.run_args

os.makedirs("logs", exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads),
           MKL_NUM_THREADS=str(a.threads))
todo = [s for s in a.seeds if not os.path.exists(f"artifacts/{a.prefix}_s{s}.joblib")]
running, t0 = [], time.time()
while todo or running:
    while todo and len(running) < a.jobs:
        s = todo.pop(0)
        tag = f"{a.prefix}_s{s}"
        cmd = [sys.executable, "-I", "run.py", *args, "--seed", str(s), "--fold-seed", "42",
               "--n-jobs", str(a.threads), "--tag", tag]
        running.append((tag, subprocess.Popen(cmd, stdout=open(f"logs/{tag}.log", "w"),
                                              stderr=subprocess.STDOUT, env=env)))
    time.sleep(2)
    for tag, p in list(running):
        if p.poll() is not None:
            running.remove((tag, p))
            print(f"{tag}: exit {p.returncode} ({time.time() - t0:.0f}s)", flush=True)
