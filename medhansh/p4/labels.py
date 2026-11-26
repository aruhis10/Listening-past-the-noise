"""Training-label strategies for checked (clean) + unchecked (noisy) recordings.

All strategies return expanded training rows (X, y, w) so that every model
family can consume soft labels through sample weights.

Strategies
----------
clean     checked recordings only.
noisy     every recording with its given label (the plain baseline).
weighted  every recording; unchecked rows down-weighted.
filter    cross-validated filtering: drop unchecked rows whose given label is
          not in the out-of-fold top-k of a model.
relabel   like filter, but confidently mislabelled rows get the predicted label.
em        EM over the true label (Dawid-Skene style). Learns the joint matrix
          J[y, o] = P(true = y, observed = o) for the unchecked pool and gives
          each unchecked recording a soft posterior over its true class,
          q_i(y) ∝ p_bal(y | x_i) · J[y, o_i]. Alternates with refitting the
          cross-fitted classifier on the soft labels.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from .models import fit_predict
from .priors import reweight

STRATEGIES = ["clean", "noisy", "weighted", "filter", "relabel", "em", "classrel", "classmap"]


def onehot(y: np.ndarray, c: int) -> np.ndarray:
    out = np.zeros((len(y), c))
    out[np.arange(len(y)), y] = 1.0
    return out


def expand_soft(X, Q, w, min_q: float = 0.05):
    """Turn soft labels Q (n, C) into weighted hard rows. w: scalar or per-row."""
    rows, cls = np.nonzero(Q >= min_q)
    w = np.broadcast_to(np.asarray(w, dtype=float), (len(Q),))
    return X[rows], cls, w[rows] * Q[rows, cls]


def domain_weights(Xc, Xu, Xte, power: float = 1.0, folds: int = 5, seed: int = 0):
    """Covariate-shift weights for unchecked rows: odds that a row looks like the
    verified domain (checked + test clips) rather than the unchecked pool.
    Uses features only (no labels); cross-fitted; normalised to mean 1."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.vstack([Xc, Xte, Xu])
    d = np.r_[np.ones(len(Xc) + len(Xte)), np.zeros(len(Xu))].astype(int)
    p = np.zeros(len(X))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, d):
        m = make_pipeline(SimpleImputer(), StandardScaler(),
                          LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"))
        p[te] = m.fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    pu = np.clip(p[d == 0], 1e-3, 1 - 1e-3)
    w = (pu / (1 - pu)) ** power
    return w / w.mean(), p


def crossfit_unchecked(Xc, yc, Xu, Qu, c, cfg, seed):
    """Balanced-prior posteriors for each unchecked row, from models that never
    saw that row. Checked rows are always in the training set."""
    p = np.zeros((len(Xu), c))
    kf = KFold(cfg["inner_folds"], shuffle=True, random_state=seed)
    uniform = np.full(c, 1.0 / c)
    for k, (tr, te) in enumerate(kf.split(Xu)):
        Xs, ys, ws = expand_soft(Xu[tr], Qu[tr], cfg["w_unchecked"])
        Xtr = np.vstack([Xc, Xs])
        ytr = np.concatenate([yc, ys])
        wtr = np.concatenate([np.full(len(yc), cfg["w_checked"]), ws])
        (pt,), prior = fit_predict(cfg["cleaner"], Xtr, ytr, wtr, [Xu[te]], c,
                                   seed=seed + k, fast=cfg["fast"])
        p[te] = reweight(pt, prior, uniform)
    return p


def em_true_labels(p_bal, ou, c, n_iter=200, eps=0.1, tol=1e-9):
    """Given fixed balanced posteriors, run EM for the joint J and soft labels q."""
    n = len(ou)
    q = p_bal.copy()
    J = np.zeros((c, c))
    for _ in range(n_iter):
        Jn = np.zeros((c, c))
        for o in range(c):
            m = ou == o
            if m.any():
                Jn[:, o] = q[m].sum(0)
        Jn = (Jn + eps / c) / (n + eps * c)
        q = p_bal * Jn[:, ou].T
        q /= q.sum(1, keepdims=True)
        if np.abs(Jn - J).max() < tol:
            J = Jn
            break
        J = Jn
    return q, J


def build_training_rows(Xc, yc, Xu, ou, c, strategy, cfg, seed=0):
    """Return (X, y, w, info) for one outer fold."""
    info: dict = {}
    wc = np.full(len(yc), cfg["w_checked"])
    # Optional per-row scale for unchecked rows (covariate-shift weights).
    u_scale = cfg.get("u_scale")
    u_scale = np.ones(len(ou)) if u_scale is None else np.asarray(u_scale, dtype=float)

    if strategy == "clean":
        return Xc, yc, np.ones(len(yc)), info
    if strategy == "noisy":
        return (np.vstack([Xc, Xu]), np.concatenate([yc, ou]),
                np.concatenate([np.ones(len(yc)), u_scale]), info)
    if strategy == "weighted":
        return (np.vstack([Xc, Xu]), np.concatenate([yc, ou]),
                np.concatenate([wc, cfg["w_unchecked"] * u_scale]), info)

    Qu = onehot(ou, c)
    if strategy in ("filter", "relabel"):
        p = crossfit_unchecked(Xc, yc, Xu, Qu, c, cfg, seed)
        rank = (-p).argsort(1)[:, : cfg["filter_topk"]]
        keep = (rank == ou[:, None]).any(1)
        y_new = ou.copy()
        if strategy == "relabel":
            conf = p.max(1) >= cfg["relabel_conf"]
            flip = ~keep & conf
            y_new[flip] = p[flip].argmax(1)
            keep = keep | flip
            info["relabelled_frac"] = float(flip.mean())
        info["kept_frac"] = float(keep.mean())
        return (np.vstack([Xc, Xu[keep]]), np.concatenate([yc, y_new[keep]]),
                np.concatenate([wc, np.full(keep.sum(), cfg["w_unchecked"])]), info)

    if strategy == "em":
        q = Qu
        J = None
        uniform = np.full(c, 1.0 / c)
        for r in range(max(1, cfg["em_rounds"])):
            if r == 0 and cfg.get("em_init") == "checked":
                # Unbiased start: a model that has only seen verified labels.
                (pu,), prior = fit_predict(cfg["cleaner"], Xc, yc, np.ones(len(yc)),
                                           [Xu], c, seed=seed, fast=cfg["fast"])
                p = reweight(pu, prior, uniform)
            else:
                p = crossfit_unchecked(Xc, yc, Xu, q, c, cfg, seed + 100 * r)
            q, J = em_true_labels(p, ou, c)
        info["noise_rate"] = float(1.0 - np.trace(J) / J.sum())
        info["pi_unchecked"] = J.sum(1) / J.sum()
        info["changed_frac"] = float((q.argmax(1) != ou).mean())
        Xs, ys, ws = expand_soft(Xu, q, cfg["w_unchecked"] * u_scale)
        return (np.vstack([Xc, Xs]), np.concatenate([yc, ys]),
                np.concatenate([wc, ws]), info)

    if strategy == "classrel":
        # Per-class label precision P(true = o | observed = o), from EM against a
        # model that has only seen verified labels (so it cannot absorb the noise).
        uniform = np.full(c, 1.0 / c)
        (pu,), prior = fit_predict(cfg["cleaner"], Xc, yc, np.ones(len(yc)), [Xu], c,
                                   seed=seed, fast=cfg["fast"])
        _, J = em_true_labels(reweight(pu, prior, uniform), ou, c)
        rel = np.diag(J) / np.clip(J.sum(0), 1e-12, None)
        info["noise_rate"] = float(1.0 - np.trace(J) / J.sum())
        info["rel_min"], info["rel_max"] = float(rel.min()), float(rel.max())
        info["rel"] = rel
        wu = cfg["w_unchecked"] * rel[ou] ** cfg.get("rel_power", 1.0) * u_scale
        return (np.vstack([Xc, Xu]), np.concatenate([yc, ou]),
                np.concatenate([wc, wu]), info)

    if strategy == "classmap":
        # The noise is systematic (e.g. most clips labelled C08 are really C38), so map
        # every noisy label to the distribution of true classes it stands for,
        # P(true | observed) from EM against a verified-only model, and use that as the
        # clip's soft label (row weights = soft membership).
        uniform = np.full(c, 1.0 / c)
        (pu,), prior = fit_predict(cfg["cleaner"], Xc, yc, np.ones(len(yc)), [Xu], c,
                                   seed=seed, fast=cfg["fast"])
        _, J = em_true_labels(reweight(pu, prior, uniform), ou, c)
        col = J / np.clip(J.sum(0, keepdims=True), 1e-12, None)   # P(true | observed)
        Q = col[:, ou].T
        info["noise_rate"] = float(1.0 - np.trace(J) / J.sum())
        info["rel"] = np.diag(col)
        info["changed_frac"] = float((Q.argmax(1) != ou).mean())
        Xs, ys, ws = expand_soft(Xu, Q, cfg["w_unchecked"] * u_scale,
                                 min_q=cfg.get("map_min", 0.1))
        return (np.vstack([Xc, Xs]), np.concatenate([yc, ys]),
                np.concatenate([wc, ws]), info)

    raise ValueError(f"unknown strategy {strategy}")
