"""Properly-sized LightGBM on agent F's 1,256 features, same 5 verified folds as kit.oof_eval.
Early stopping uses an INNER validation split of the fold's own verified TRAIN rows (never the query fold).
Usage: python arena/gbm/gbm_oof.py W_UNV [--folds 0,1,2,3,4] [--lr 0.05] [--leaves 15] [--ff 0.2]
Saves arena/oof/G_<tag>.npy (only when all 5 folds are run).
"""
import os, sys, time, argparse
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox"))
import kit  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("w_unv", type=float)
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--leaves", type=int, default=15)
ap.add_argument("--ff", type=float, default=0.2)
ap.add_argument("--min_leaf", type=int, default=10)
ap.add_argument("--max_rounds", type=int, default=3000)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--tag", default=None)
a = ap.parse_args()
tag = a.tag or f"w{a.w_unv:g}_l{a.leaves}_ff{a.ff:g}"

Z = np.load(os.path.join(ROOT, "arena", "agent_P", "_X.npz"))   # F's raw feature blocks, rows = kit.load_train() order
X = np.hstack([Z[n] for n in ["CLIP", "D", "MOD", "MF40", "TEMP", "HP"]]).astype(np.float32)
df = kit.load_train()
assert len(df) == len(X)
Y = df.label.map(kit.CIDX).values
V = df.checked.values == 1
ver_idx = np.where(V)[0]
ver = df[V].reset_index(drop=True)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=0).split(ver, ver.label))

params = dict(objective="multiclass", num_class=41, learning_rate=a.lr, num_leaves=a.leaves,
              min_data_in_leaf=a.min_leaf, feature_fraction=a.ff, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, max_bin=63, num_threads=a.threads, verbose=-1, seed=0)

oof = np.zeros((len(ver), 41)); folds = [int(f) for f in a.folds.split(",")]
for f in folds:
    t = time.time()
    te = FOLDS[f][1]; q = ver_idx[te]
    tr = np.setdiff1d(np.arange(len(df)), q)
    trv = tr[V[tr]]
    fit_v, es_v = train_test_split(trv, test_size=0.2, stratify=Y[trv], random_state=f)  # inner early-stop set (verified only)
    fit_idx = np.setdiff1d(tr, es_v)
    w = np.where(V[fit_idx], 1.0, a.w_unv)
    dtr = lgb.Dataset(X[fit_idx], Y[fit_idx], weight=w, free_raw_data=False)
    dva = lgb.Dataset(X[es_v], Y[es_v], reference=dtr)
    m = lgb.train(params, dtr, a.max_rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    P = m.predict(X[q], num_iteration=m.best_iteration)
    oof[te] = P
    print(f"[G_{tag}] fold {f}: MAP@3={kit.map3(ver.label.values[te], P):.4f} best_iter={m.best_iteration} ({time.time()-t:.0f}s)", flush=True)

np.save(os.path.join(ROOT, "arena", "gbm", f"part_{tag}_f{'-'.join(map(str, folds))}.npy"), oof)
if len(folds) == 5:
    np.save(os.path.join(kit.OOF_DIR, f"G_{tag}.npy"), oof)
    m, mp = kit.scores(ver.label, oof)
    print(f"[G_{tag}] OOF MAP@3 = {m:.4f} | prior-corrected = {mp:.4f}", flush=True)
