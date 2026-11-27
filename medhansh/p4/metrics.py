"""Metrics with optional per-row weights (used to re-weight the checked clips,
which have 10 or 40 clips per class, towards a target class mix)."""
import numpy as np


def _weights(w, n):
    return np.ones(n) if w is None else np.asarray(w, dtype=float)


def top_k(proba: np.ndarray, k: int = 3) -> np.ndarray:
    return np.argsort(-proba, axis=1, kind="stable")[:, :k]


def map_at_k(y_true, proba, k: int = 3, w=None) -> float:
    """MAP@k with one true label per row: 1/rank of the true label, else 0."""
    hits = top_k(proba, k) == np.asarray(y_true)[:, None]
    ap = (hits / np.arange(1, k + 1)).sum(1)
    w = _weights(w, len(ap))
    return float((ap * w).sum() / w.sum())


def accuracy(y_true, proba, w=None) -> float:
    ok = (proba.argmax(1) == np.asarray(y_true)).astype(float)
    w = _weights(w, len(ok))
    return float((ok * w).sum() / w.sum())


def log_loss(y_true, proba, w=None) -> float:
    p = np.clip(proba[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    w = _weights(w, len(p))
    return float(-(np.log(p) * w).sum() / w.sum())
