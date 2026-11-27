"""Soft (Sinkhorn) vs hard (capacitated top-1 assignment) class balancing on
test-sized resamples of the checked out-of-fold rows.

Hard: after full Sinkhorn balancing, each clip's top-1 class is assigned
greedily so every class receives its quota (n/C) of top-1 predictions; ranks
2-3 are the clip's next most likely classes.

    python -I tools/hard_balance_check.py --tag final_top8
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from p4.ensemble import blend  # noqa: E402
from p4.priors import sinkhorn_balance  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--n", type=int, default=1592)
a = ap.parse_args()


def hard_rank(q, quota):
    """Top-3 lists with a capacitated greedy top-1 assignment."""
    n, c = q.shape
    cap = quota.copy()
    top1 = np.full(n, -1)
    for flat in np.argsort(-q, axis=None):
        i, k = divmod(flat, c)
        if top1[i] < 0 and cap[k] > 0:
            top1[i] = k
            cap[k] -= 1
    rest = np.argsort(-q, axis=1)
    ranks = np.empty((n, 3), int)
    for i in range(n):
        others = [k for k in rest[i] if k != top1[i]][:2]
        ranks[i] = [top1[i], *others]
    return ranks


def map3_from_ranks(y, ranks):
    return float(((ranks == y[:, None]) / np.arange(1, 4)).sum(1).mean())


def map3(y, p):
    return map3_from_ranks(y, np.argsort(-p, 1)[:, :3])


art = joblib.load(f"artifacts/{a.tag}.joblib")
yc = art["y_checked"]
oof = blend(art["oof"], art["weights"]) if len(art["oof"]) > 1 else next(iter(art["oof"].values()))
c = oof.shape[1]
by_class = [np.flatnonzero(yc == k) for k in range(c)]
rng = np.random.default_rng(0)


def exact():
    base = np.full(c, a.n // c)
    base[rng.choice(c, a.n - base.sum(), replace=False)] += 1
    return base


for label, fn in (("exactly balanced", exact),
                  ("multinomial around uniform", lambda: rng.multinomial(a.n, np.full(c, 1.0 / c))),
                  ("Dirichlet(50) perturbed", lambda: rng.multinomial(a.n, rng.dirichlet(np.full(c, 50.0))))):
    res = {"none": [], "soft0.5": [], "soft1": [], "hard": []}
    for _ in range(a.reps):
        counts = fn()
        idx = np.concatenate([rng.choice(by_class[k], size=counts[k], replace=True) for k in range(c)])
        p, y = oof[idx], yc[idx]
        res["none"].append(map3(y, p))
        res["soft0.5"].append(map3(y, sinkhorn_balance(p, strength=0.5)))
        q = sinkhorn_balance(p, strength=1.0)
        res["soft1"].append(map3(y, q))
        quota = np.full(c, len(y) // c)
        quota[: len(y) - quota.sum()] += 1
        res["hard"].append(map3_from_ranks(y, hard_rank(q, quota)))
    print(f"{label:28s} " + "  ".join(f"{k}={np.mean(v):.4f}" for k, v in res.items()))
