"""Cache view C (clean per-clip stats from arena/clean/extract.py --pad zero, non-X_ columns) aligned to train.csv + test.csv order -> _X2_all.npy"""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); te = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
a = pd.read_pickle(os.path.join(ROOT, "work/clean/train_zero_stats.pkl")).loc[tr.id]
b = pd.read_pickle(os.path.join(ROOT, "work/clean/test_zero_stats.pkl")).loc[te.id]
cols = [c for c in a.columns if not c.startswith("X_")]
X = np.vstack([a[cols].values, b[cols].values]).astype(np.float32); assert np.isfinite(X).all()
np.save(os.path.join(ROOT, "arena", "graph", "_X2_all.npy"), X); print("C view", X.shape)
