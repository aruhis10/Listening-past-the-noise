"""Cache extra graph views aligned to the node order (train.csv + test.csv):
  T = agent F's blocks on silence-trimmed caches, P = agent F's blocks on PCEN caches."""
import os, sys, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "arena", "agent_F")); import feats
tr = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); te = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
def mat(ids, a, f):
    b = feats.blocks(list(ids), a, f, n_jobs=4); return np.hstack([b[k] for k in ["CLIP", "D", "MOD", "MF40", "TEMP", "HP"]])
for name, dtr, dte in [("T", "full_train_trim", "test_trim"), ("P", "full_train_pcen", "test_pcen")]:
    X = np.vstack([mat(tr.id, os.path.join(ROOT, "data/audio/audio/train"), os.path.join(ROOT, "work", dtr)),
                   mat(te.id, os.path.join(ROOT, "data/audio/audio/test"), os.path.join(ROOT, "work", dte))]).astype(np.float32)
    assert np.isfinite(X).all(); np.save(os.path.join(ROOT, "arena", "graph", f"_X{name}_all.npy"), X); print(name, X.shape, flush=True)
