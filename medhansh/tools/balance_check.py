"""Does Sinkhorn class balancing help on a (nearly) balanced test-sized set?

Resamples the checked out-of-fold rows into test-sized sets (1,592 clips):
exactly balanced (38-39 per class), multinomial around uniform, and Dirichlet-
perturbed; compares MAP@3 without balancing and with balancing strength s.

    python -I tools/balance_check.py --tag blend_u7
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from p4.ensemble import blend  # noqa: E402
from p4.metrics import map_at_k  # noqa: E402
from p4.priors import sinkhorn_balance  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--reps", type=int, default=40)
ap.add_argument("--n", type=int, default=1592)
a = ap.parse_args()

art = joblib.load(f"artifacts/{a.tag}.joblib")
yc = art["y_checked"]
oof = blend(art["oof"], art["weights"]) if len(art["oof"]) > 1 else next(iter(art["oof"].values()))
c = oof.shape[1]
by_class = [np.flatnonzero(yc == k) for k in range(c)]
rng = np.random.default_rng(0)
strengths = (0.0, 0.25, 0.5, 0.75, 1.0)


def exact():
    base = np.full(c, a.n // c)
    base[rng.choice(c, a.n - base.sum(), replace=False)] += 1
    return base


def run(counts_fn, label):
    res = {s: [] for s in strengths}
    for _ in range(a.reps):
        counts = counts_fn()
        idx = np.concatenate([rng.choice(by_class[k], size=counts[k], replace=True) for k in range(c)])
        p, y = oof[idx], yc[idx]
        for s in strengths:
            res[s].append(map_at_k(y, sinkhorn_balance(p, strength=s) if s else p))
    print(f"{label:30s} " + "  ".join(f"s={s:<4}: {np.mean(v):.4f}" for s, v in res.items()))


run(exact, "exactly balanced")
run(lambda: rng.multinomial(a.n, np.full(c, 1.0 / c)), "multinomial around uniform")
run(lambda: rng.multinomial(a.n, rng.dirichlet(np.full(c, 50.0))), "Dirichlet(50) perturbed")
run(lambda: rng.multinomial(a.n, rng.dirichlet(np.full(c, 10.0))), "Dirichlet(10) perturbed")
