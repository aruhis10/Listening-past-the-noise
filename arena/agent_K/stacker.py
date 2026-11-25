"""Agent K level-2 stackers over level-1 OOF probability matrices (n, 41).

API (default config = the REPORT.md winner):
    st = Stacker(); st.fit(oof_dict, labels, meta=None); P = st.predict(prob_dict, meta=None)
or module-level  fit(oof_dict, labels, meta=None) / predict(prob_dict, meta=None).
labels: array of class strings 'C01'..'C41' or ints 0..40. prob_dict: model name -> (n,41).

Kinds
  "wlog"  : logit_c = sum_m a_m * log p_m,c (+ b_c if bias_l2 is not None); a_m >= 0 fit by
            L2-penalised cross-entropy (a "per-model temperature x weight" log-blend).
  "lgbrank": LightGBM binary on (clip, class) rows, features = per-model p_c, log p_c, rank of c,
            margin to the top class, blend stats; score ranks classes.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

NC = 41
EPS = 1e-6


def _y(labels):
    labels = np.asarray(labels)
    if labels.dtype.kind in "iu":
        return labels.astype(int)
    return np.array([int(str(l)[1:]) - 1 for l in labels])


def _logs(prob_dict, names):
    out = []
    for n in names:
        p = np.asarray(prob_dict[n], dtype=float)
        p = np.clip(p / p.sum(1, keepdims=True), EPS, 1)
        out.append(np.log(p))
    return np.stack(out, 0)  # (M, n, 41)


class Stacker:
    def __init__(self, kind="wlog", models=("A", "B", "D", "F", "S", "W"), w_l2=1.0, bias_l2=None,
                 sample_weight=None, lgb_params=None, seed=0, prior_shift=False, train_prior=None, beta_l2=1.0, fixed_beta=None):
        self.kind, self.models, self.w_l2, self.bias_l2 = kind, list(models), w_l2, bias_l2
        self.sample_weight, self.lgb_params, self.seed = sample_weight, lgb_params, seed
        self.prior_shift, self.train_prior, self.beta_l2 = prior_shift, train_prior, beta_l2
        self.fixed_beta = fixed_beta

    def _dvec(self, y):
        """d_c = log(pi_verified / pi_train), centred. pi_verified from the fit labels (+1e-3 smoothing)."""
        tp = self.train_prior
        if tp is None:
            import os, sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sandbox"))
            import kit
            tp = kit.load_train().label.value_counts(normalize=True).reindex(kit.CLASSES).values
        ver = np.bincount(y, minlength=NC) / len(y)
        d = np.log((ver + 1e-3) / np.asarray(tp, float))
        return d - d.mean()

    # ---------------- wlog ----------------
    def _fit_wlog(self, L, y, sw):
        M, n, _ = L.shape
        use_b = self.bias_l2 is not None
        use_d = bool(self.prior_shift) or self.fixed_beta is not None
        d = self._dvec(y) if use_d else np.zeros(NC)
        self.d_ = d
        npar = M + (NC if use_b else 0)
        a0 = np.full(M, 1.0 / M)
        x0 = np.concatenate([a0, np.zeros(NC)]) if use_b else a0
        x0 = np.concatenate([x0, [self.fixed_beta or 0.0]])  # last param = beta (frozen at 0 unless prior_shift)
        sw = np.ones(n) if sw is None else sw / sw.mean()
        Y = np.zeros((n, NC)); Y[np.arange(n), y] = 1

        def f(x):
            a, beta = x[:M], x[-1]
            z = np.tensordot(a, L, 1) + beta * d
            if use_b:
                z = z + x[M:-1]
            lse = logsumexp(z, 1)
            p = np.exp(z - lse[:, None])
            loss = (sw * (lse - z[np.arange(n), y])).sum() / n + self.w_l2 * ((a - a0) ** 2).sum() / n
            G = (p - Y) * sw[:, None] / n  # (n,41)
            ga = np.einsum("mnc,nc->m", L, G) + 2 * self.w_l2 * (a - a0) / n
            loss += self.beta_l2 * beta ** 2 / n
            gbeta = [(G * d).sum() + 2 * self.beta_l2 * beta / n]
            if use_b:
                b = x[M:-1]
                loss += self.bias_l2 * (b ** 2).sum() / n
                gb = G.sum(0) + 2 * self.bias_l2 * b / n
                return loss, np.concatenate([ga, gb, gbeta])
            return loss, np.concatenate([ga, gbeta])

        bounds = [(0, None)] * M + [(None, None)] * (npar - M) + [(self.fixed_beta, self.fixed_beta) if self.fixed_beta is not None else ((None, None) if use_d else (0, 0))]
        r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
        self.a_ = r.x[:M]
        self.beta_ = r.x[-1]
        self.b_ = (r.x[M:-1] if use_b else np.zeros(NC)) + self.beta_ * d

    def _pred_wlog(self, L):
        z = np.tensordot(self.a_, L, 1) + self.b_
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    # ---------------- lgbrank ----------------
    @staticmethod
    def _feats(L, meta):
        M, n, C = L.shape
        P = np.exp(L)
        rank = np.argsort(np.argsort(-L, 2), 2).astype(float)  # 0 = top
        top = L.max(2, keepdims=True)
        mean_l = L.mean(0)  # (n,C) equal-weight log blend
        mean_rank = np.argsort(np.argsort(-mean_l, 1), 1).astype(float)
        cols = [P[m] for m in range(M)] + [L[m] for m in range(M)] + [rank[m] for m in range(M)] + \
               [(L[m] - top[m]) for m in range(M)] + \
               [mean_l - mean_l.max(1, keepdims=True), mean_rank, L.std(0), (rank < 3).sum(0).astype(float)]
        X = np.stack(cols, -1).reshape(n * C, -1)
        if meta is not None:
            meta = np.asarray(meta, float).reshape(n, -1)
            X = np.hstack([X, np.repeat(meta, C, 0)])
        return X

    def _fit_lgb(self, L, y, meta, sw):
        import lightgbm as lgb
        M, n, C = L.shape
        X = self._feats(L, meta)
        t = np.zeros((n, C)); t[np.arange(n), y] = 1
        w = np.ones(n) if sw is None else sw / sw.mean()
        # keep only each clip's top-10 candidates (by equal-weight blend) to balance rows
        keep = (np.argsort(np.argsort(-L.mean(0), 1), 1) < 10).reshape(-1)
        prm = dict(objective="binary", learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=40,
                   subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, n_estimators=300,
                   n_jobs=2, random_state=self.seed, verbose=-1)
        if self.lgb_params:
            prm.update(self.lgb_params)
        self.lgb_ = lgb.LGBMClassifier(**prm)
        self.lgb_.fit(X[keep], t.reshape(-1)[keep], sample_weight=np.repeat(w, C)[keep])

    def _pred_lgb(self, L, meta):
        M, n, C = L.shape
        s = self.lgb_.predict_proba(self._feats(L, meta))[:, 1].reshape(n, C)
        keep = np.argsort(np.argsort(-L.mean(0), 1), 1) < 10
        # outside the top-10 candidate set fall back to tiny blend-based scores (preserve order)
        base = np.exp(L.mean(0)); base = base / base.sum(1, keepdims=True)
        s = np.where(keep, s + 1e-3, 1e-3 * base)
        return s / s.sum(1, keepdims=True)

    # ---------------- API ----------------
    def fit(self, oof_dict, labels, meta=None, sample_weight=None):
        y = _y(labels)
        L = _logs(oof_dict, self.models)
        sw = sample_weight if sample_weight is not None else self.sample_weight
        if self.kind == "wlog":
            self._fit_wlog(L, y, sw)
        elif self.kind == "lgbrank":
            self._fit_lgb(L, y, meta, sw)
        else:
            raise ValueError(self.kind)
        return self

    def predict(self, prob_dict, meta=None):
        L = _logs(prob_dict, self.models)
        return self._pred_wlog(L) if self.kind == "wlog" else self._pred_lgb(L, meta)


# Winner (REPORT.md): learned weights on B/A/F log-probs + fixed partial prior shift toward the verified mix.
DEFAULT = dict(kind="wlog", models=("B", "A", "F"), w_l2=1.0, fixed_beta=0.15)
_ST = None


def fit(oof_dict, labels, meta=None):
    global _ST
    _ST = Stacker(**DEFAULT).fit(oof_dict, labels, meta)
    return _ST


def predict(prob_dict, meta=None):
    return _ST.predict(prob_dict, meta)
