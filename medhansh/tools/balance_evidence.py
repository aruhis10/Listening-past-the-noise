"""Is the test set *exactly* balanced? Compare the Sinkhorn class scales the
test predictions need with those that exactly-balanced and multinomial
resamples of the checked out-of-fold rows need.

    python -I tools/balance_evidence.py --tag blend_u7
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from p4.ensemble import blend  # noqa: E402
from p4.priors import sinkhorn_scale  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--reps", type=int, default=40)
a = ap.parse_args()

art = joblib.load(f"artifacts/{a.tag}.joblib")
yc = art["y_checked"]
oof = blend(art["oof"], art["weights"]) if len(art["oof"]) > 1 else next(iter(art["oof"].values()))
tst = blend(art["tst"], art["weights"]) if len(art["tst"]) > 1 else next(iter(art["tst"].values()))
c, n = oof.shape[1], len(tst)
by_class = [np.flatnonzero(yc == k) for k in range(c)]
rng = np.random.default_rng(1)


def scales(counts):
    idx = np.concatenate([rng.choice(by_class[k], size=counts[k], replace=True) for k in range(c)])
    return np.log(sinkhorn_scale(oof[idx]))


exact = np.full(c, n // c)
exact[: n - exact.sum()] += 1
bal = np.array([scales(rng.permutation(exact)) for _ in range(a.reps)])
mult = np.array([scales(rng.multinomial(n, np.full(c, 1.0 / c))) for _ in range(a.reps)])
ref = bal.mean(0)
t = np.log(sinkhorn_scale(tst))

rms = lambda v: float(np.sqrt(np.mean(v ** 2)))  # noqa: E731
print(f"log-scale spread needed: test={rms(t - t.mean()):.3f}  exact-balanced OOF={rms(ref - ref.mean()):.3f}")
print(f"corr(test scales, exact-balanced OOF scales) = {np.corrcoef(t, ref)[0, 1]:.3f}")
print(f"residual RMS vs exact-balanced reference: test={rms((t - t.mean()) - (ref - ref.mean())):.3f}")
print(f"  expected if exactly balanced : {np.mean([rms((b - b.mean()) - (ref - ref.mean())) for b in bal]):.3f}")
print(f"  expected if multinomial      : {np.mean([rms((m - m.mean()) - (ref - ref.mean())) for m in mult]):.3f}")
