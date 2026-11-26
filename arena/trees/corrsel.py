"""Correlation-guided feature construction/selection, fit on training rows only.
1) standardize; 2) rank by ANOVA-F on verified rows; 3) greedy de-duplication: drop a feature if |r| > R_DUP with an
already kept, more discriminative one; 4) derived features: for pairs of kept top features with R_LO < |r| <= R_DUP,
z_i - sign(r) z_j (a contrast / ratio in log units), kept only if more discriminative than both parents; 5) top K."""
import numpy as np
from sklearn.feature_selection import f_classif

class CorrSelect:
    def __init__(self, K=300, r_dup=.95, r_lo=.6, n_top=150, n_derived=120):
        self.K, self.r_dup, self.r_lo, self.n_top, self.n_derived = K, r_dup, r_lo, n_top, n_derived
    def fit(self, X, y, ver):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9; Z = (X - self.mu) / self.sd
        F = np.nan_to_num(f_classif(Z[ver], y[ver])[0]); order = np.argsort(-F); order = order[X[:, order].std(0) > 1e-8]
        C = np.corrcoef(Z[ver][:, order[:800]].T); kept = []
        for a in range(len(C)):
            if all(abs(C[a, b]) <= self.r_dup for b in kept): kept.append(a)
        kept_idx = order[:800][kept]
        top = kept_idx[: self.n_top]; Ct = np.corrcoef(Z[ver][:, top].T)
        pairs = [(i, j, np.sign(Ct[i, j])) for i in range(len(top)) for j in range(i + 1, len(top)) if self.r_lo < abs(Ct[i, j]) <= self.r_dup]
        if pairs:
            D = np.stack([Z[ver][:, top[i]] - s * Z[ver][:, top[j]] for i, j, s in pairs], 1)
            Fd = np.nan_to_num(f_classif(D, y[ver])[0]); gain = Fd - np.maximum(F[top[[p[0] for p in pairs]]], F[top[[p[1] for p in pairs]]])
            good = np.argsort(-gain)[: self.n_derived]; good = good[gain[good] > 0]
            self.pairs = [(top[pairs[g][0]], top[pairs[g][1]], pairs[g][2], Fd[g]) for g in good]
        else: self.pairs = []
        cand = [(F[k], ("raw", k)) for k in kept_idx] + [(fd, ("der", (i, j, s))) for i, j, s, fd in self.pairs]
        cand.sort(key=lambda t: -t[0]); self.sel = [c[1] for c in cand[: self.K]]
        self.n_der = sum(1 for s in self.sel if s[0] == "der"); return self
    def transform(self, X):
        Z = (X - self.mu) / self.sd
        return np.stack([Z[:, s[1]] if s[0] == "raw" else Z[:, s[1][0]] - s[1][2] * Z[:, s[1][1]] for s in self.sel], 1)
