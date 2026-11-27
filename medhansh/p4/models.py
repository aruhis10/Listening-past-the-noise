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
_LDA_CACHE: dict = {}  # per-process cache of LDA eigendecompositions (see LDAkNN._lda)

ALL_MODELS = ["lgbm", "xgb", "cat", "logreg", "ldaknn", "ldaprop", "svm", "et", "knn"]


class LDAkNN(ClassifierMixin, BaseEstimator):
    """Weighted shrinkage LDA projection, then weighted cosine kNN voting.

    Sample weights enter the class means, the within/between scatter matrices
    and the neighbour votes, so soft (EM) labels and down-weighted noisy rows
    are handled consistently. Discriminant analysis and kNN are both on the
    competition's allowed list.
    """

    def __init__(self, n_neighbors: int = 40, shrinkage: float = 0.2, temp: float = 10.0,
                 lda_weights: str = "sample", eig_power: float = 0.0, n_components: int = 0):
        self.n_neighbors = n_neighbors
        self.shrinkage = shrinkage
        self.temp = temp
        self.lda_weights = lda_weights  # "sample" or "uniform" (LDA ignores row weights)
        self.eig_power = eig_power      # scale each direction by eigenvalue**eig_power
        self.n_components = n_components  # keep this many directions (0 = all c-1)

    def _lw(self, w):
        """Row weights for fitting the LDA (votes/seeds always use the sample weights)."""
        return np.ones_like(w) if self.lda_weights == "uniform" else w

    def _lda(self, X, idx, w, c):
        """Weighted shrinkage LDA projection (d, c-1). Decompositions are cached per
        process, so variants that only rescale or truncate directions share them."""
        d = X.shape[1]
        key = (X.shape, round(float(X.sum()), 6), round(float(X[::97].sum()), 6),
               hash(np.asarray(idx).tobytes()), hash(np.asarray(w, float).tobytes()),
               self.shrinkage, c)
        hit = _LDA_CACHE.get(key)
        if hit is None:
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
            vals, vecs = eigh(sb, sw)
            top = min(c - 1, d)
            hit = (vals[::-1][:top].copy(), vecs[:, ::-1][:, :top].copy())
            if len(_LDA_CACHE) > 64:
                _LDA_CACHE.clear()
            _LDA_CACHE[key] = hit
        vals, vecs = hit
        k = min(c - 1, d)
        if getattr(self, "n_components", 0):
            k = min(k, self.n_components)
        P = vecs[:, :k]
        if getattr(self, "eig_power", 0.0):
            lam = np.clip(vals[:k], 1e-12, None)
            P = P * (lam / lam.max()) ** self.eig_power
        return P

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
        self._fit_proj(X, idx, self._lw(w), len(self.classes_))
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
                 alpha: float = 0.9, n_iter: int = 30, self_train: int = 0,
                 pseudo_frac: float = 0.5, pseudo_w: float = 1.0, pseudo_balanced: bool = True,
                 lda_weights: str = "sample", eig_power: float = 0.0, n_components: int = 0):
        super().__init__(n_neighbors=n_neighbors, shrinkage=shrinkage, temp=temp,
                         lda_weights=lda_weights, eig_power=eig_power,
                         n_components=n_components)
        self.alpha = alpha
        self.n_iter = n_iter
        self.self_train = self_train
        self.pseudo_frac = pseudo_frac
        self.pseudo_w = pseudo_w
        self.pseudo_balanced = pseudo_balanced

    def fit(self, X, y, sample_weight=None):
        super().fit(X, y, sample_weight)
        if self.self_train or getattr(self, "lp_em", 0):  # kept to refit the embedding
            self.X_ = np.asarray(X, dtype=np.float32)
        if getattr(self, "prior_mu", 0) > 0:  # supervised prior for every node
            self.prior_model_ = LogisticRegression(C=self.prior_C, max_iter=3000).fit(
                np.asarray(X, dtype=float), self.idx_, sample_weight=self.w_)
            self.prior_tr_ = self._prior(X)
        return self

    def _prior(self, X):
        P = np.zeros((len(X), len(self.classes_)))
        P[:, self.prior_model_.classes_] = self.prior_model_.predict_proba(np.asarray(X, dtype=float))
        return P

    def _propagate(self, zq, seeds=None):
        """Label spreading over train + query nodes. seeds: optional
        (query_row_index, class_index, weight) arrays for pseudo-labelled queries.
        With graph_clean > 0, noisy (non-maximal-weight) training seeds are first
        re-weighted by how much their graph neighbours support their label."""
        if getattr(self, "graph_clean", 0):
            out, nb = self._propagate_once(zq, seeds, self.w_, return_neighbour=True)
            w = self.w_.copy()
            noisy = w < w.max() - 1e-9
            q = nb[: len(self.w_)]
            agree = q[np.arange(len(w)), self.idx_] / (q.max(1) + 1e-12)
            w[noisy] *= agree[noisy] ** self.graph_clean
            return self._propagate_once(zq, seeds, w)
        return self._propagate_once(zq, seeds, self.w_)

    def _knn_graph(self, z):
        from scipy import sparse
        from sklearn.neighbors import NearestNeighbors

        n = len(z)
        k = min(self.n_neighbors + 1, n)
        dist, ind = NearestNeighbors(n_neighbors=k, metric="cosine").fit(z).kneighbors(z)
        wts = np.exp(self.temp * (-dist[:, 1:]))          # sim - 1 = -cosine distance
        rows = np.repeat(np.arange(n), k - 1)
        W = sparse.csr_matrix((wts.ravel(), (rows, ind[:, 1:].ravel())), shape=(n, n))
        return (W + W.T) * 0.5

    def _lp_em(self, X_list):
        """EM between propagation and the LDA views: the graph's neighbour opinion of
        each noisy training clip (own seed excluded) is combined with its label's
        class precision (its seed weight) into a posterior over the true class; the
        LDA views are refitted on these soft labels and propagation is re-run with
        soft seeds. Rows at the maximum weight (checked clips) stay hard-labelled."""
        c = len(self.classes_)
        w = self.w_
        trusted = w >= w.max() - 1e-9
        Ytr = np.zeros((len(w), c))
        Ytr[np.arange(len(w)), self.idx_] = w
        for _ in range(self.lp_em):
            zq = [self._embed(X) for X in X_list]
            _, nb = self._propagate_once(zq, None, None, return_neighbour=True, seed_matrix=Ytr)
            q = nb[: len(w)]
            q = q / (q.sum(1, keepdims=True) + 1e-12)
            r = np.clip(w, 1e-3, 1 - 1e-3)
            prior = np.repeat(((1 - r) / (c - 1))[:, None], c, axis=1)
            prior[np.arange(len(w)), self.idx_] = r
            post = q * prior
            post /= post.sum(1, keepdims=True) + 1e-12
            post[trusted] = 0.0
            post[trusted, self.idx_[trusted]] = 1.0
            # refit the LDA views on soft labels (expanded rows, weight = posterior)
            rows, cls = np.nonzero(post >= 0.05)
            self._fit_proj(self.X_[rows], cls, self._lw(post[rows, cls]) if
                           self.lda_weights != "uniform" else post[rows, cls], c)
            self.z_ = self._embed(self.X_)
            Ytr = post * np.where(trusted, w, post.max(1))[:, None]
        return self._propagate_once([self._embed(X) for X in X_list], None, None,
                                    seed_matrix=Ytr)

    def _propagate_once(self, zq, seeds, seed_w, return_neighbour=False, seed_matrix=None):
        from scipy import sparse

        z_all = np.vstack([self.z_] + zq)
        n_tr, n = len(self.z_), len(z_all)
        n_views = len(getattr(self, "projs_", [None]))
        if getattr(self, "graph_mode", "concat") == "avg" and n_views > 1:
            # One kNN graph per view (its own neighbours), averaged.
            blocks = np.array_split(z_all, n_views, axis=1)
            W = sum(self._knn_graph(b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12))
                    for b in blocks) / n_views
        else:
            W = self._knn_graph(z_all)
        dinv = 1.0 / np.sqrt(np.asarray(W.sum(1)).ravel() + 1e-12)
        S = sparse.diags(dinv) @ W @ sparse.diags(dinv)
        c = len(self.classes_)
        Y = np.zeros((n, c))
        if seed_matrix is not None:
            Y[:n_tr] = seed_matrix
        else:
            np.add.at(Y, (np.arange(n_tr), self.idx_), seed_w)
        if getattr(self, "prior_mu", 0) > 0 and getattr(self, "_qprior", None) is not None:
            Y += self.prior_mu * np.vstack([self.prior_tr_] + self._qprior)
        if seeds is not None:
            qi, ci, wi = seeds
            np.add.at(Y, (n_tr + qi, ci), wi)
        Fm = Y.copy()
        for _ in range(self.n_iter):
            Fm = self.alpha * (S @ Fm) + (1 - self.alpha) * Y
        out, start = [], n_tr
        for z in zq:
            p = np.clip(Fm[start:start + len(z)], 0, None)
            p += 1e-3 * p.sum(1, keepdims=True) / c + 1e-12
            out.append(p / p.sum(1, keepdims=True))
            start += len(z)
        if return_neighbour:  # mass arriving from neighbours only (no own seed)
            return out, np.clip(np.asarray(S @ Fm), 0, None)
        return out

    def _pseudo_select(self, P):
        """Most confident query rows; per predicted class if pseudo_balanced."""
        conf, lab = P.max(1), P.argmax(1)
        if not self.pseudo_balanced:
            return np.flatnonzero(conf >= np.quantile(conf, 1 - self.pseudo_frac)), lab
        per_class = max(1, int(round(self.pseudo_frac * len(P) / P.shape[1])))
        sel = []
        for k in range(P.shape[1]):
            rows = np.flatnonzero(lab == k)
            sel.extend(rows[np.argsort(-conf[rows])[:per_class]])
        return np.array(sorted(sel), dtype=int), lab

    def predict_proba_joint(self, X_list):
        X_list = [np.asarray(X, dtype=float) for X in X_list]
        self._qprior = ([self._prior(X) for X in X_list]
                        if getattr(self, "prior_mu", 0) > 0 else None)
        if getattr(self, "lp_em", 0):
            return self._lp_em(X_list)
        out = self._propagate([self._embed(X) for X in X_list])
        for _ in range(self.self_train):
            # Transductive self-training: no query labels are used, only predictions.
            sel, lab = self._pseudo_select(np.vstack(out))
            Q = np.vstack(X_list)[sel]
            Xa = np.vstack([self.X_, Q])
            ia = np.concatenate([self.idx_, lab[sel]])
            wa = np.concatenate([self._lw(self.w_), np.full(len(sel), self.pseudo_w)])
            self._fit_proj(Xa, ia, wa, len(self.classes_))
            self.z_ = self._embed(self.X_)
            out = self._propagate([self._embed(X) for X in X_list],
                                  seeds=(sel, lab[sel], np.full(len(sel), self.pseudo_w)))
        return out


class LDAProp2(LDAProp):
    """Multi-view label propagation: one weighted LDA per feature view, each
    embedding L2-normalised and concatenated, so the graph's cosine similarity is
    the average of the views' similarities. `split` is the column where view 2
    starts (int) or a tuple of view boundaries, e.g. (1108, 3668) for 3 views."""

    def __init__(self, split=0, n_neighbors: int = 25, shrinkage: float = 0.2,
                 temp: float = 10.0, alpha: float = 0.5, n_iter: int = 30, self_train: int = 0,
                 pseudo_frac: float = 0.5, pseudo_w: float = 1.0, pseudo_balanced: bool = True,
                 lda_weights: str = "sample", kernel_dim: int = 0, kernel_gamma: float = 0.5,
                 kernel_views=None, graph_clean: float = 0.0, graph_mode: str = "concat",
                 prior_mu: float = 0.0, prior_C: float = 0.02, eig_power: float = 0.0,
                 n_components: int = 0, lp_em: int = 0):
        super().__init__(n_neighbors=n_neighbors, shrinkage=shrinkage, temp=temp,
                         alpha=alpha, n_iter=n_iter, self_train=self_train,
                         pseudo_frac=pseudo_frac, pseudo_w=pseudo_w,
                         pseudo_balanced=pseudo_balanced, lda_weights=lda_weights,
                         eig_power=eig_power, n_components=n_components)
        self.split = split
        self.graph_clean = graph_clean  # exponent of neighbour agreement (0 = off)
        self.graph_mode = graph_mode    # "concat": one kNN on all views; "avg": per-view kNN averaged
        self.prior_mu = prior_mu        # >0: every node also seeded with a LogReg prior
        self.prior_C = prior_C
        self.lp_em = lp_em              # rounds of propagation <-> LDA EM (0 = off)
        # Kernel Fisher discriminant (approx.): RBF Nystroem map per view, then LDA.
        self.kernel_dim = kernel_dim
        self.kernel_gamma = kernel_gamma      # gamma = kernel_gamma / view_dim
        self.kernel_views = kernel_views      # None = all views, else tuple of view indices

    def _bounds(self, d):
        s = (self.split,) if np.isscalar(self.split) else tuple(self.split)
        return [0, *s, d]

    def _use_kernel(self, v):
        if not getattr(self, "kernel_dim", 0):
            return False
        kv = getattr(self, "kernel_views", None)
        return kv is None or v in (kv if not np.isscalar(kv) else (kv,))

    def _fit_proj(self, X, idx, w, c):
        from sklearn.kernel_approximation import Nystroem

        b = self._bounds(X.shape[1])
        self.projs_, self.maps_ = [], []
        for v, (lo, hi) in enumerate(zip(b[:-1], b[1:])):
            Xv = X[:, lo:hi]
            ny = None
            if self._use_kernel(v):
                ny = Nystroem(kernel="rbf", gamma=self.kernel_gamma / (hi - lo),
                              n_components=min(self.kernel_dim, len(Xv)),
                              random_state=v).fit(Xv)
                Xv = ny.transform(Xv)
            self.maps_.append(ny)
            self.projs_.append(self._lda(Xv, idx, w, c))

    def _embed(self, X):
        X = np.asarray(X, dtype=float)
        b = self._bounds(X.shape[1])
        maps = getattr(self, "maps_", [None] * len(self.projs_))
        zs = []
        for (lo, hi), P, ny in zip(zip(b[:-1], b[1:]), self.projs_, maps):
            Xv = X[:, lo:hi] if ny is None else ny.transform(X[:, lo:hi])
            z = Xv @ P
            zs.append(z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12))
        return np.hstack(zs) / np.sqrt(len(zs))


class LDAkNN2(LDAkNN):
    """Two-view weighted LDA -> cosine kNN (same embedding as LDAProp2)."""

    def __init__(self, split=0, n_neighbors: int = 40, shrinkage: float = 0.2,
                 temp: float = 20.0, lda_weights: str = "sample", eig_power: float = 0.0,
                 n_components: int = 0):
        super().__init__(n_neighbors=n_neighbors, shrinkage=shrinkage, temp=temp,
                         lda_weights=lda_weights, eig_power=eig_power,
                         n_components=n_components)
        self.split = split

    _bounds = LDAProp2._bounds
    _use_kernel = LDAProp2._use_kernel
    _fit_proj = LDAProp2._fit_proj
    _embed = LDAProp2._embed


class MVStack(LDAkNN2):
    """Second-stage classifier on the multi-view LDA embedding (views L2-normalised
    and concatenated, ~40 dims per view). head: 'logreg', 'svm' (RBF, Platt) or 'lgbm'."""

    def __init__(self, split=0, shrinkage: float = 0.2, lda_weights: str = "uniform",
                 eig_power: float = 0.0, n_components: int = 0, head: str = "logreg",
                 head_C: float = 1.0, seed: int = 0):
        super().__init__(split=split, shrinkage=shrinkage, lda_weights=lda_weights,
                         eig_power=eig_power, n_components=n_components)
        self.head = head
        self.head_C = head_C
        self.seed = seed

    def fit(self, X, y, sample_weight=None):
        super().fit(X, y, sample_weight)
        Z, t, w = self.z_, self.idx_, self.w_
        if self.head == "logreg":
            self.head_ = LogisticRegression(C=self.head_C, max_iter=3000).fit(Z, t, sample_weight=w)
        elif self.head == "svm":
            self.head_ = CalibratedClassifierCV(SVC(C=self.head_C, gamma="scale"), method="sigmoid",
                                                cv=3, ensemble=False).fit(Z, t, sample_weight=w)
        elif self.head == "lgbm":
            from lightgbm import LGBMClassifier
            self.head_ = LGBMClassifier(objective="multiclass", n_estimators=400, learning_rate=0.05,
                                        num_leaves=15, min_child_samples=10, subsample=0.8,
                                        subsample_freq=1, colsample_bytree=0.5,
                                        random_state=self.seed, n_jobs=N_JOBS, verbose=-1
                                        ).fit(Z, t, sample_weight=w)
        else:
            raise ValueError(self.head)
        return self

    def predict_proba(self, X):
        P = np.full((len(X), len(self.classes_)), 1e-9)
        P[:, self.head_.classes_] = self.head_.predict_proba(self._embed(X))
        return P / P.sum(1, keepdims=True)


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
    if name == "mvstack":
        return make_pipeline(SimpleImputer(), StandardScaler(), MVStack(seed=seed))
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
