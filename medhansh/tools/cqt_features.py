"""Extract the constant-Q / pitch view (p4/features_cqt.py) for every train and
test clip and save it as a run.py --extra file.

    python -I tools/cqt_features.py --data data --out cache/cqt.joblib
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

from p4.features_cqt import cqt_features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="cache/cqt.joblib")
ap.add_argument("--n-jobs", type=int, default=-1)
a = ap.parse_args()


def safe(path):
    try:
        return cqt_features(path)
    except Exception as exc:
        print(f"failed {path}: {exc!r}", flush=True)
        return None


root = os.path.join(a.data, "audio", "audio")
tr_ids = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})["id"].tolist()
te_ids = pd.read_csv(os.path.join(a.data, "test.csv"), dtype={"id": str})["id"].tolist()
t0 = time.time()
paths = ([os.path.join(root, "train", i + ".wav") for i in tr_ids]
         + [os.path.join(root, "test", i + ".wav") for i in te_ids])
out = Parallel(n_jobs=a.n_jobs, verbose=2, batch_size=8)(delayed(safe)(p) for p in paths)
dim = next(o.shape[0] for o in out if o is not None)
X = np.vstack([o if o is not None else np.full(dim, np.nan, np.float32) for o in out])
joblib.dump({"Xtr": X[: len(tr_ids)], "Xte": X[len(tr_ids):], "train_ids": tr_ids,
             "test_ids": te_ids}, a.out)
print(f"saved {a.out}: {X.shape[1]} dims, {sum(o is None for o in out)} failures, "
      f"{time.time() - t0:.0f}s")
