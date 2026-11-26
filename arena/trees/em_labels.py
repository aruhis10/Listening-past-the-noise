"""Noisy-label EM weights for unverified rows: P(given label correct | x) under a per-class flip rate rho_c."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

def em_weights(Z, y, ver, iters=2, rho0=.5, shrink=20, w_unv=.05, C=.05, seed=0):
    n = len(y); w = np.where(ver, 1.0, w_unv); rho = np.full(41, rho0)
    for _ in range(iters):
        p = np.zeros(n)
        for tr, te in StratifiedKFold(4, shuffle=True, random_state=seed).split(Z, y):
            m = LogisticRegression(C=C, max_iter=400).fit(Z[tr], y[tr], sample_weight=w[tr])
            pp = np.zeros((len(te), 41)); pp[:, m.classes_] = m.predict_proba(Z[te]); p[te] = pp[np.arange(len(te)), y[te]]
        # E-step: posterior that the given label is correct; uniform-ish alternative mass = (1-p)
        post = (1 - rho[y]) * p / ((1 - rho[y]) * p + rho[y] * (1 - p) / 40 + 1e-12)   # wrong label ~ uniform over other 40
        post = np.where(ver, 1.0, post)
        # M-step: per-class flip rate on unverified rows, shrunk to global
        u = ~ver; g = 1 - post[u].mean()
        for c in range(41):
            m_ = u & (y == c); k = m_.sum(); rho[c] = ((1 - post[m_]).sum() + shrink * g) / (k + shrink) if k else g
        w = np.where(ver, 1.0, post)
    return w, rho
