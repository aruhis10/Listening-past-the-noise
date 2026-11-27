"""Paired bootstrap of two runs/blends on the same checked out-of-fold clips:
how often does A beat B in class-balanced MAP@3 when the clips are resampled
(stratified by class)?

    python -I tools/paired_bootstrap.py --a final_top8 --b final_top5
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from p4.ensemble import blend  # noqa: E402
from p4.metrics import top_k  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--reps", type=int, default=5000)
args = ap.parse_args()


def load(tag):
    art = joblib.load(f"artifacts/{tag}.joblib")
    p = blend(art["oof"], art["weights"]) if len(art["oof"]) > 1 else next(iter(art["oof"].values()))
    return art["y_checked"], p


ya, pa = load(args.a)
yb, pb = load(args.b)
assert np.array_equal(ya, yb)
y = ya
ap_a = ((top_k(pa, 3) == y[:, None]) / np.arange(1, 4)).sum(1)
ap_b = ((top_k(pb, 3) == y[:, None]) / np.arange(1, 4)).sum(1)
c = y.max() + 1
by_class = [np.flatnonzero(y == k) for k in range(c)]
rng = np.random.default_rng(0)
diffs = np.empty(args.reps)
for r in range(args.reps):
    # class-balanced score: mean over classes of the mean AP within the class
    da = db = 0.0
    for rows in by_class:
        s = rows[rng.integers(0, len(rows), len(rows))]
        da += ap_a[s].mean()
        db += ap_b[s].mean()
    diffs[r] = (da - db) / c
point = np.mean([ap_a[r].mean() - ap_b[r].mean() for r in by_class])
print(f"{args.a} - {args.b}: class-balanced MAP@3 diff = {point:+.4f} "
      f"(95% CI {np.percentile(diffs, 2.5):+.4f} .. {np.percentile(diffs, 97.5):+.4f}); "
      f"P(A > B) = {(diffs > 0).mean():.3f}; clips where they differ: "
      f"{np.mean(ap_a != ap_b):.3f}")
