"""Sanity check of the EM pieces on simulated posteriors with known truth.

x ~ N(2·e_y, I) gives exact balanced-prior posteriors softmax(2x), so both EM
procedures should recover the true noise rate and class prior.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from p4.labels import em_true_labels  # noqa: E402
from p4.metrics import map_at_k  # noqa: E402
from p4.priors import saerens_em  # noqa: E402

rng = np.random.default_rng(0)
C, n, NOISE = 10, 8000, 0.3
pi = rng.dirichlet(np.ones(C) * 2)


def sample(n):
    y = rng.choice(C, n, p=pi)
    x = rng.normal(0, 1, (n, C))
    x[np.arange(n), y] += 2.0
    z = 2 * x
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return y, p / p.sum(1, keepdims=True)


# 1) EM over the true label for a noisy pool.
y, p_bal = sample(n)
o = np.where(rng.random(n) < NOISE, rng.integers(0, C, n), y)
q, J = em_true_labels(p_bal, o, C)
print(f"true noise rate      {np.mean(o != y):.3f}   EM estimate {1 - np.trace(J) / J.sum():.3f}")
print(f"prior L1 error       {np.abs(J.sum(1) / J.sum() - pi).sum():.3f}")
print(f"acc given labels     {np.mean(o == y):.3f}")
print(f"acc classifier only  {np.mean(p_bal.argmax(1) == y):.3f}")
print(f"acc EM posterior     {np.mean(q.argmax(1) == y):.3f}")

# 2) Saerens prior re-estimation on a skewed, unlabelled test set.
yt, pt = sample(4000)
adj, pi_hat = saerens_em(pt, np.full(C, 1.0 / C))
print(f"test prior L1 error  {np.abs(pi_hat - pi).sum():.3f} (uniform guess {np.abs(1 / C - pi).sum():.3f})")
print(f"MAP@3 uniform prior  {map_at_k(yt, pt):.4f}   Saerens {map_at_k(yt, adj):.4f}")
