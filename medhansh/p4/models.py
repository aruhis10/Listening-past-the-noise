"""Model zoo restricted to the families the competition rules allow."""
from __future__ import annotations

import os

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

N_JOBS = os.cpu_count() or 4

ALL_MODELS = ["lgbm", "xgb", "cat", "logreg", "ldaknn", "ldaprop", "svm", "et", "knn"]


class LDAkNN(ClassifierMixin, BaseEstimator):
    """Weighted shrinkage LDA projection, then weighted cosine kNN voting.

    Sample weights enter the class means, the within/between scatter matrices
    and the neighbour votes, so soft (EM) labels and down-weighted noisy rows
    are handled consistently. Discriminant analysis and kNN are both on the
    competition's allowed list.
    """

    def __init__(self, n_neighbors: int = 40, shrinkage: float = 0.2, temp: float = 10.0):
        self.n_neighbors = n_neighbors
        self.shrinkage = shrinkage
        self.temp = temp

    def _lda(self, X, idx, w, c):
        """Weighted shrinkage LDA projection (d, c-1)."""
        d = X.shape[1]
        wc = np.bincount(idx, weights=w, minlength=c)
        onehot = np.zeros((len(idx), c))
        onehot[np.arange(len(idx)), idx] = w
        means = onehot.T @ X / np.clip(wc, 1e-12, None)[:, None]
        overall = w @ X / w.sum()
        r = X - means[idx]
        sw = (r * w[:, None]).T @ r / w.sum()
        sw = (1 - self.shrinkage) * sw + self.shrinkage * (np.trace(sw) / d) * np.eye(d)
        dm = means - overall
        sb = (dm * (wc / wc.sum())[:, None]).T @ dm
        _, vecs = eigh(sb, sw)
        return vecs[:, ::-1][:, : min(c - 1, d)]

    def _fit_proj(self, X, idx, w, c):
        self.proj_ = self._lda(X, idx, w, c)

    def _embed(self, X):
        z = np.asarray(X, dtype=float) @ self.proj_
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self.classes_ = np.unique(y)
        idx = np.searchsorted(self.classes_, y)
        self._fit_proj(X, idx, w, len(self.classes_))
        self.z_ = self._embed(X)
        self.idx_, self.w_ = idx, w
        return self

    def predict_proba(self, X):
        z = self._embed(X)
        sims = z @ self.z_.T
        k = min(self.n_neighbors, sims.shape[1])
        nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        votes = self.w_[nn] * np.exp(self.temp * (np.take_along_axis(sims, nn, 1) - 1.0))
        c = len(self.classes_)
        p = np.zeros((len(z), c))
        np.add.at(p, (np.repeat(np.arange(len(z)), k), self.idx_[nn].ravel()), votes.ravel())
        p += 1e-3 * p.sum(1, keepdims=True) / c + 1e-12
        return p / p.sum(1, keepdims=True)


class LDAProp(LDAkNN):
    """LDA embedding + label propagation (Zhou et al. 2004) over a cosine kNN
    graph of training rows *and* the unlabelled query rows (validation/test).

    Transductive: all query sets are propagated jointly, so clean test clips can
    reinforce each other. Seeds are the training rows' (weighted) labels.
    """

    def __init__(self, n_neighbors: int = 15, shrinkage: float = 0.2, temp: float = 10.0,
                 alpha: float = 0.9, n_iter: int = 30):
        super().__init__(n_neighbors=n_neighbors, shrinkage=shrinkage, temp=temp)
        self.alpha = alpha
        self.n_iter = n_iter

    def predict_proba_joint(self, X_list):
        from scipy import sparse
        from sklearn.neighbors import NearestNeighbors

        zq = [self._embed(X) for X in X_list]
        z_all = np.vstack([self.z_] + zq)
        n_tr, n = len(self.z_), len(z_all)
        k = min(self.n_neighbors + 1, n)
        dist, ind = NearestNeighbors(n_neighbors=k, metric="cosine").fit(z_all).kneighbors(z_all)
        wts = np.exp(self.temp * (-dist[:, 1:]))          # sim - 1 = -cosine distance
        rows = np.repeat(np.arange(n), k - 1)
        W = sparse.csr_matrix((wts.ravel(), (rows, ind[:, 1:].ravel())), shape=(n, n))
        W = (W + W.T) * 0.5
        dinv = 1.0 / np.sqrt(np.asarray(W.sum(1)).ravel() + 1e-12)
        S = sparse.diags(dinv) @ W @ sparse.diags(dinv)
        c = len(self.classes_)
        Y = np.zeros((n, c))
        np.add.at(Y, (np.arange(n_tr), self.idx_), self.w_)
        Fm = Y.copy()
        for _ in range(self.n_iter):
            Fm = self.alpha * (S @ Fm) + (1 - self.alpha) * Y
        out, start = [], n_tr
        for z in zq:
            p = np.clip(Fm[start:start + len(z)], 0, None)
            p += 1e-3 * p.sum(1, keepdims=True) / c + 1e-12
            out.append(p / p.sum(1, keepdims=True))
            start += len(z)
        return out


class LDAProp2(LDAProp):
    """Multi-view label propagation: one weighted LDA per feature view, each
    embedding L2-normalised and concatenated, so the graph's cosine similarity is
    the average of the views' similarities. `split` is the column where view 2
    starts (int) or a tuple of view boundaries, e.g. (1108, 3668) for 3 views."""

    def __init__(self, split=0, n_neighbors: int = 25, shrinkage: float = 0.2,
                 temp: float = 10.0, alpha: float = 0.5, n_iter: int = 30):
        super().__init__(n_neighbors=n_neighbors, shrinkage=shrinkage, temp=temp,
                         alpha=alpha, n_iter=n_iter)
        self.split = split

    def _bounds(self, d):
        s = (self.split,) if np.isscalar(self.split) else tuple(self.split)
        return [0, *s, d]

    def _fit_proj(self, X, idx, w, c):
        b = self._bounds(X.shape[1])
        self.projs_ = [self._lda(X[:, lo:hi], idx, w, c) for lo, hi in zip(b[:-1], b[1:])]

    def _embed(self, X):
        X = np.asarray(X, dtype=float)
        b = self._bounds(X.shape[1])
        zs = []
        for (lo, hi), P in zip(zip(b[:-1], b[1:]), self.projs_):
            z = X[:, lo:hi] @ P
            zs.append(z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12))
        return np.hstack(zs) / np.sqrt(len(zs))


class LDAkNN2(LDAkNN):
    """Two-view weighted LDA -> cosine kNN (same embedding as LDAProp2)."""

    def __init__(self, split=0, n_neighbors: int = 40, shrinkage: float = 0.2,
                 temp: float = 20.0):
        super().__init__(n_neighbors=n_neighbors, shrinkage=shrinkage, temp=temp)
        self.split = split

    _bounds = LDAProp2._bounds
    _fit_proj = LDAProp2._fit_proj
    _embed = LDAProp2._embed


def _make(name: str, seed: int, fast: bool):
    n_trees = 60 if fast else None
    if name in ("lgbm", "lgbm_clean"):
        from lightgbm import LGBMClassifier
        clean = name == "lgbm_clean"
        return LGBMClassifier(
            objective="multiclass",
            n_estimators=n_trees or (300 if clean else 900),
            learning_rate=0.06 if clean else 0.03,
            num_leaves=15 if clean else 31,
            min_child_samples=10, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.4, reg_lambda=1.0,
            random_state=seed, n_jobs=N_JOBS, verbose=-1)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=n_trees or 700, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.4, min_child_weight=1.0,
            reg_lambda=1.0, tree_method="hist", random_state=seed, n_jobs=N_JOBS)
    if name == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=n_trees or 1000, learning_rate=0.06, depth=6,
            loss_function="MultiClass", random_seed=seed, verbose=0,
            thread_count=N_JOBS, allow_writing_files=False)
    if name == "logreg":
        return make_pipeline(SimpleImputer(), StandardScaler(),
                             LogisticRegression(C=0.2, max_iter=4000))
    if name == "svm":
        # Platt-calibrated RBF-SVM (SVC(probability=True) is deprecated in sklearn 1.9).
        return make_pipeline(SimpleImputer(), StandardScaler(),
                             CalibratedClassifierCV(SVC(C=8.0, gamma="scale"),
                                                    method="sigmoid", cv=3,
                                                    ensemble=False))
    if name == "ldaknn":
        return make_pipeline(SimpleImputer(), StandardScaler(), LDAkNN())
    if name == "ldaprop":
        return make_pipeline(SimpleImputer(), StandardScaler(), LDAProp())
    if name == "ldaprop2":  # set the view boundary with --param ldaprop2...:split=<n>
        return make_pipeline(SimpleImputer(), StandardScaler(), LDAProp2())
    if name == "ldaknn2":
        return make_pipeline(SimpleImputer(), StandardScaler(), LDAkNN2())
    if name == "et":
        return ExtraTreesClassifier(n_estimators=n_trees or 800, max_features="sqrt",
                                    n_jobs=N_JOBS, random_state=seed)
    if name == "knn":
        return make_pipeline(SimpleImputer(), StandardScaler(),
                             KNeighborsClassifier(n_neighbors=15, weights="distance"))
    raise ValueError(f"unknown model {name}")


def _fit(model, X, y, w):
    steps = getattr(model, "steps", None)
    if steps is not None:
        last = steps[-1][0]
        if last == "kneighborsclassifier":
            return model.fit(X, y)  # kNN has no sample weights
        return model.fit(X, y, **{f"{last}__sample_weight": w})
    return model.fit(X, y, sample_weight=w)


def fit_predict(name: str, Xtr, ytr, wtr, Xte_list, n_classes: int,
                seed: int = 0, fast: bool = False, params: dict | None = None):
    """Fit one model and return full-width (n, n_classes) probabilities for
    each matrix in Xte_list, plus the weighted training class prior.

    `name` may carry a variant suffix ("ldaknn.k80"); the part before the dot
    picks the model and `params` are set on its final estimator."""
    enc = LabelEncoder().fit(ytr)  # XGBoost needs contiguous labels
    model = _make(name.split(".")[0], seed, fast)
    if params:
        est = model.steps[-1][1] if hasattr(model, "steps") else model
        est.set_params(**params)
    _fit(model, Xtr, enc.transform(ytr), wtr)
    cols = enc.inverse_transform(np.arange(len(enc.classes_)))
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "predict_proba_joint"):  # transductive: all query sets at once
        pre = model[:-1] if hasattr(model, "steps") else None
        qs = [pre.transform(X) if pre is not None else X for X in Xte_list]
        raw = est.predict_proba_joint(qs)
    else:
        raw = [model.predict_proba(X) for X in Xte_list]
    outs = []
    for Xte, pr in zip(Xte_list, raw):
        p = np.full((len(Xte), n_classes), 1e-6)
        p[:, cols] = pr
        outs.append(p / p.sum(1, keepdims=True))
    prior = np.bincount(ytr, weights=wtr, minlength=n_classes)
    prior = (prior + 1e-3) / (prior + 1e-3).sum()
    return outs, prior
