"""Calibration and class-prior handling.

The checked subset is balanced (same count per class) while the unchecked pool
and the test set may not be. Models are therefore converted to balanced-prior
posteriors for validation, and the test prior is either left uniform, set to the
EM estimate of the true class mix, or re-estimated on the test set itself with
the Saerens-Latinne-Decaestecker (2002) EM procedure.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from .metrics import log_loss


def normalize(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


def reweight(p: np.ndarray, prior_from: np.ndarray, prior_to: np.ndarray) -> np.ndarray:
    """Move posteriors from one class prior to another (Bayes rule)."""
    return normalize(p * (np.asarray(prior_to) / np.clip(prior_from, 1e-12, None)))


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1.0)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    # Lower bound keeps a perfectly separated OOF set from collapsing T to ~0.
    res = minimize_scalar(lambda t: log_loss(y, apply_temperature(p, t)),
                          bounds=(0.2, 10.0), method="bounded")
    return float(res.x)


def sinkhorn_scale(p: np.ndarray, target=None, n_iter: int = 200) -> np.ndarray:
    """Per-class scale s such that normalize(p * s) has column sums `target`
    (default: equal shares) - Sinkhorn-Knopp with rows kept as distributions."""
    n, c = p.shape
    target = np.full(c, n / c) if target is None else np.asarray(target) * n / np.sum(target)
    q = normalize(p)
    s = np.ones(c)
    for _ in range(n_iter):
        f = target / q.sum(0)
        s *= f
        q = q * f
        q = q / q.sum(1, keepdims=True)
    return s / np.exp(np.log(s).mean())


def sinkhorn_balance(p: np.ndarray, target=None, strength: float = 1.0) -> np.ndarray:
    """Transductive class balancing: normalize(p * s**strength); strength 1 makes
    every class receive the same predicted mass, 0 leaves p unchanged."""
    return normalize(p * sinkhorn_scale(p, target) ** strength)


def saerens_em(p: np.ndarray, prior_train: np.ndarray, n_iter: int = 500,
               tol: float = 1e-8, alpha: float = 1.0):
    """Estimate the class prior of an unlabelled set and adjust its posteriors.

    p: calibrated posteriors under prior_train. alpha: Dirichlet smoothing on
    the prior estimate so that rare classes never collapse to zero.
    Returns (adjusted posteriors, estimated prior).
    """
    n, c = p.shape
    pi = np.asarray(prior_train, dtype=float).copy()
    q = p
    for _ in range(n_iter):
        q = reweight(p, prior_train, pi)
        new = (q.sum(0) + alpha) / (n + alpha * c)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    return reweight(p, prior_train, pi), pi
