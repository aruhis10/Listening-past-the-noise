"""Cache agent F's feature blocks for ALL train (data/train.csv order) + test clips into arena/graph/_X_all.npz.
Unlabeled test features are used only as graph nodes (transductive), never their labels (there are none)."""
import os, sys, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "arena", "agent_F")); import feats
tr = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); te = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
def mat(ids, a, f):
    b = feats.blocks(list(ids), a, f, n_jobs=4); return np.hstack([b[k] for k in ["CLIP", "D", "MOD", "MF40", "TEMP", "HP"]]), b["CLIP_cols"]
Xtr, c1 = mat(tr.id, os.path.join(ROOT, "data/audio/audio/train"), os.path.join(ROOT, "work/full_train/features"))
Xte, c2 = mat(te.id, os.path.join(ROOT, "data/audio/audio/test"), os.path.join(ROOT, "work/test/features"))
assert c1 == c2 and Xtr.shape[1] == Xte.shape[1]
np.savez(os.path.join(ROOT, "arena", "graph", "_X_all.npz"), X=np.vstack([Xtr, Xte]).astype(np.float32), ids=np.r_[tr.id.values, te.id.values], n_train=len(tr))
print(Xtr.shape, Xte.shape)
