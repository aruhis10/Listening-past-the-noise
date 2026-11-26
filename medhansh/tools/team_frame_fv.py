"""Fisher vectors on the team's per-frame arrays (log-mel 128 + MFCC 20 from
arena/featurize.py), PCA-reduced to 40 dims first. Saves a run.py --extra file.

    python -I tools/team_frame_fv.py --feat-root <feat-root> --data data --out cache/teamFV.joblib
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from p4.features import fisher_vectors  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--feat-root", required=True)
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="cache/teamFV.joblib")
ap.add_argument("--k", type=int, default=32)
ap.add_argument("--dims", type=int, default=40)
ap.add_argument("--max-frames", type=int, default=200)
a = ap.parse_args()


def load(path):
    f = np.load(path).astype(np.float32)
    if len(f) > a.max_frames:
        f = f[np.linspace(0, len(f) - 1, a.max_frames).astype(int)]
    return f


tr_ids = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})["id"].tolist()
te_ids = pd.read_csv(os.path.join(a.data, "test.csv"), dtype={"id": str})["id"].tolist()
fr_tr = Parallel(n_jobs=8)(delayed(load)(os.path.join(a.feat_root, "train", "frames", i + ".npy")) for i in tr_ids)
fr_te = Parallel(n_jobs=8)(delayed(load)(os.path.join(a.feat_root, "test", "frames", i + ".npy")) for i in te_ids)

stack = np.vstack(fr_tr)
rng = np.random.default_rng(0)
stack = stack[rng.choice(len(stack), min(len(stack), 200_000), replace=False)]
mu, sd = stack.mean(0), stack.std(0) + 1e-6
pca = PCA(a.dims, random_state=0).fit((stack - mu) / sd)  # unsupervised, train frames only
proj = lambda f: pca.transform((f - mu) / sd).astype(np.float32)  # noqa: E731
pr_tr, pr_te = [proj(f) for f in fr_tr], [proj(f) for f in fr_te]
fv = fisher_vectors(pr_tr + pr_te, k=a.k, seed=0, fit_frames=pr_tr)
joblib.dump({"Xtr": fv[: len(pr_tr)], "Xte": fv[len(pr_tr):], "train_ids": tr_ids, "test_ids": te_ids},
            a.out)
print(f"saved {a.out}: {fv.shape[1]} dims, PCA {a.dims} explains {pca.explained_variance_ratio_.sum():.2f}")
