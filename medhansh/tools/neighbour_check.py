"""Are there near-duplicate (same-source) clips between test and train?

Raw-feature cosine similarity (standardised, no LDA) of each test clip and
each checked clip to its nearest *other* training clip, and - for checked clips,
whose label is known - how often that nearest neighbour carries the same label
as a function of similarity. Very high similarity with ~100% label agreement
would mean near-duplicates the LDA embedding cannot exploit.

    python -I tools/neighbour_check.py --data data --feats cache/teamF.joblib
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--feats", default="cache/teamF.joblib")
a = ap.parse_args()

ex = joblib.load(a.feats)
Xtr, Xte = np.nan_to_num(ex["Xtr"].astype(float)), np.nan_to_num(ex["Xte"].astype(float))
allx = np.vstack([Xtr, Xte])
mu, sd = allx.mean(0), allx.std(0) + 1e-9
Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
Ztr /= np.linalg.norm(Ztr, axis=1, keepdims=True) + 1e-12
Zte /= np.linalg.norm(Zte, axis=1, keepdims=True) + 1e-12

train = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})
labels = train["label"].values
checked = train["checked"].values == 1

S_tt = Ztr @ Ztr.T
np.fill_diagonal(S_tt, -1)
nn_tr, sim_tr = S_tt.argmax(1), S_tt.max(1)
S_te = Zte @ Ztr.T
nn_te, sim_te = S_te.argmax(1), S_te.max(1)

qs = [50, 90, 99]
print("nearest-train-neighbour cosine similarity percentiles:")
print("  test clips    " + "  ".join(f"p{q}={np.percentile(sim_te, q):.4f}" for q in qs)
      + f"  max={sim_te.max():.4f}")
print("  checked clips " + "  ".join(f"p{q}={np.percentile(sim_tr[checked], q):.4f}" for q in qs)
      + f"  max={sim_tr[checked].max():.4f}")
print("  all train     " + "  ".join(f"p{q}={np.percentile(sim_tr, q):.4f}" for q in qs))
for thr in (0.95, 0.98, 0.99, 0.995):
    print(f"  share with a neighbour above {thr}: test={np.mean(sim_te > thr):.3f} "
          f"checked={np.mean(sim_tr[checked] > thr):.3f}")

print("checked clips: does the nearest training neighbour share the label?")
ci = np.flatnonzero(checked)
agree = labels[nn_tr[ci]] == labels[ci]
nb_checked = checked[nn_tr[ci]]
edges = [-1, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (sim_tr[ci] > lo) & (sim_tr[ci] <= hi)
    if m.any():
        print(f"  sim ({lo:.2f},{hi:.2f}]: n={m.sum():4d} same label={agree[m].mean():.2f} "
              f"(neighbour checked: {nb_checked[m].mean():.2f})")
