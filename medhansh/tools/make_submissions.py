"""Write final submission files from a run/blend artifact: the uniform-prior
predictions with Sinkhorn class balancing at several strengths, each checked
against sample_submission.csv (row count, id order, three valid codes).

    python -I tools/make_submissions.py --tag blend_u10 --data data --strengths 0 0.5 1
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p4.ensemble import write_submission  # noqa: E402
from p4.priors import sinkhorn_balance  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--data", default="data")
ap.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.5, 1.0])
a = ap.parse_args()

art = joblib.load(f"artifacts/{a.tag}.joblib")
p = art["variants"]["uniform"]
classes = art["classes"]
sample = pd.read_csv(os.path.join(a.data, "sample_submission.csv"))
os.makedirs("submissions", exist_ok=True)
for s in a.strengths:
    q = sinkhorn_balance(p, strength=s) if s > 0 else p
    path = f"submissions/{a.tag}_uniform_bal{s:g}.csv"
    write_submission(path, art["test_ids"], art["id_col"], q, classes)
    sub = pd.read_csv(path)
    labels = sub["label"].str.split()
    ok = (len(sub) == len(sample)
          and (sub[sub.columns[0]].astype(str).values == sample[sample.columns[0]].astype(str).values).all()
          and labels.map(len).eq(3).all()
          and labels.map(lambda r: set(r) <= set(classes) and len(set(r)) == 3).all())
    counts = np.bincount(q.argmax(1), minlength=len(classes))
    print(f"{path}: format {'OK' if ok else 'PROBLEM'} | top-1 predictions per class "
          f"min={counts.min()} median={int(np.median(counts))} max={counts.max()}")
