"""Saerens-Latinne-Decaestecker (2002) EM: re-estimate class priors on an UNLABELED set from a model's posteriors,
then re-weight the posteriors. P: (n,41) probabilities, pi_tr: (41,) prior the model was trained under."""
import numpy as np

def em_prior(P, pi_tr, iters=100, alpha=1.0, tol=1e-6, floor=1e-4):
    P = P / P.sum(1, keepdims=True); pi_tr = np.maximum(pi_tr, floor); pi = pi_tr.copy()
    for _ in range(iters):
        Q = P * (pi / pi_tr); Q /= Q.sum(1, keepdims=True)
        new = np.maximum(Q.mean(0), floor); new /= new.sum()
        if np.abs(new - pi).max() < tol: pi = new; break
        pi = new
    pi = alpha * pi + (1 - alpha) * pi_tr
    Q = P * (pi / pi_tr); return Q / Q.sum(1, keepdims=True), pi
