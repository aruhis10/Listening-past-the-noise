"""MAP@3 on muffled (< 8 kHz bandwidth) vs full-band checked clips for any 620-row OOF matrix(es).
Usage: python arena/graph/subgroup.py NAME=path.npy ...   (rows = checked clips in train.csv order)"""
import os, sys, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); ver = tr[tr.checked == 1]
y = ver.label.map([f"C{i:02d}" for i in range(1, 42)].index).values
bw = pd.read_pickle(os.path.join(ROOT, "work/clean/train_zero_stats.pkl")).X_BW_eff_bw.loc[ver.id].values; mu = bw < 8000
for kv in sys.argv[1:]:
    n, p = kv.split("=", 1); o = np.load(p); r = (o > o[np.arange(len(y)), y][:, None]).sum(1); ap = np.where(r < 3, 1 / (r + 1), 0)
    print(f"{n:22s} all {ap.mean():.4f} | muffled (n={mu.sum()}) {ap[mu].mean():.4f} | full-band (n={(~mu).sum()}) {ap[~mu].mean():.4f}")
