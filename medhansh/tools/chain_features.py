"""Extract the recording-chain view (p4/features_chain.py) for all clips and
print a quick diagnostic: 1-nearest-neighbour label agreement of checked clips
using only these features (chance is roughly 1/41).

    python -I tools/chain_features.py --data data --out cache/chain.joblib
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from p4.features_chain import chain_features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="cache/chain.joblib")
a = ap.parse_args()

root = os.path.join(a.data, "audio", "audio")
train = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})
tr_ids = train["id"].tolist()
te_ids = pd.read_csv(os.path.join(a.data, "test.csv"), dtype={"id": str})["id"].tolist()
paths = ([os.path.join(root, "train", i + ".wav") for i in tr_ids]
         + [os.path.join(root, "test", i + ".wav") for i in te_ids])
t0 = time.time()
X = np.vstack(Parallel(n_jobs=-1, batch_size=16)(delayed(chain_features)(p) for p in paths))
X = np.nan_to_num(X)
joblib.dump({"Xtr": X[: len(tr_ids)], "Xte": X[len(tr_ids):], "train_ids": tr_ids,
             "test_ids": te_ids}, a.out)
print(f"saved {a.out}: {X.shape[1]} dims in {time.time() - t0:.0f}s")

# diagnostic: do recording-chain features alone link same-class clips?
Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
Ztr = Z[: len(tr_ids)]
labels = train["label"].values
chk = np.flatnonzero(train["checked"].values == 1)
d = ((Ztr[chk, None, :] - Ztr[None, :, :]) ** 2).sum(-1)
d[np.arange(len(chk)), chk] = np.inf
nn = d.argmin(1)
same = labels[nn] == labels[chk]
nb_chk = train["checked"].values[nn] == 1
print(f"1-NN same label (checked queries): {same.mean():.3f} overall; "
      f"{same[nb_chk].mean():.3f} when the neighbour is also checked (n={nb_chk.sum()})")
for frac in (0.1, 0.25):
    k = int(len(chk) * frac)
    close = np.argsort(d.min(1))[:k]
    print(f"  closest {int(frac * 100)}% of pairs: same label {same[close].mean():.3f}")
