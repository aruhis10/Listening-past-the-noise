"""Is the label noise systematic? For each observed (noisy) label, estimate the
distribution of true classes with EM over the true label against a model trained
on verified clips only (same machinery as --strategy classrel), and report the
least reliable labels' top true classes.

    python -I tools/noise_structure.py --data data
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p4.labels import em_true_labels  # noqa: E402
from p4.models import fit_predict  # noqa: E402
from p4.priors import reweight  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--feats", nargs="+", default=["cache/teamF.joblib"])
a = ap.parse_args()

train = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})
classes = np.array(sorted(train["label"].unique()))
c = len(classes)
y = np.searchsorted(classes, train["label"].values)
chk = train["checked"].values == 1
X = np.hstack([joblib.load(f)["Xtr"] for f in a.feats]).astype(float)

(pu,), prior = fit_predict("logreg.c", X[chk], y[chk], np.ones(chk.sum()), [X[~chk]], c,
                           params={"C": 0.05})
p_bal = reweight(pu, prior, np.full(c, 1.0 / c))
q, J = em_true_labels(p_bal, y[~chk], c)
col = J / J.sum(0, keepdims=True)              # P(true | observed)
prec = np.diag(col)
print(f"estimated noise rate {1 - np.trace(J) / J.sum():.3f}")
for o in np.argsort(prec)[:10]:
    top = np.argsort(-col[:, o])[:3]
    n_obs = int((y[~chk] == o).sum())
    print(f"  observed {classes[o]} (n={n_obs:3d}, precision {prec[o]:.2f}): true -> "
          + ", ".join(f"{classes[t]} {col[t, o]:.2f}" for t in top))
# how concentrated is the wrong-label mass? (max share of a single other class)
off = col.copy()
np.fill_diagonal(off, 0)
share = off.max(0) / np.clip(off.sum(0), 1e-12, None)
print(f"largest single wrong-class share per observed label: median {np.median(share):.2f}, "
      f"max {share.max():.2f} ({classes[share.argmax()]})")
