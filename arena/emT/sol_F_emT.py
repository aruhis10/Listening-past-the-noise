"""Agent F with a LEARNED label-noise model (EM over a 41x41 transition matrix T[c, j] = P(given j | true c)).
1) out-of-fold class posteriors p(c|x) for every training row (F's LogReg, 4 folds, unverified weight w_lr);
2) EM on unverified rows: q_i(c) ∝ p_i(c) T[c, given_i];  T[c, :] ∝ sum_i q_i(c) [given_i = .] + Dirichlet prior
   (prior favours the diagonal with strength `prior_diag`, rest spread over observed confusion);
3) refit F with soft labels: each unverified row is expanded into its top-3 true-class candidates weighted
   w_lr * q_i(c); LDA and kNN use the most likely true class with weight w_knn * max q.
Verified rows keep their label with weight 1. Everything is refit inside the fold it is given."""
import os, sys, importlib.util, numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("F_emT_base", os.path.join(os.path.dirname(HERE), "agent_F", "solution.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
CFG = dict(w_lr=F.CFG["w_lr"], w_knn=F.CFG["w_knn"], prior_diag=float(os.environ.get("EMT_DIAG", 20)), prior_off=1.0,
           em_iters=30, topk=3, lam=float(os.environ.get("EMT_LAM", 1.0)))
STATS = {}

def em_T(P, g, iters, prior_diag, prior_off):
    n, K = P.shape; T = np.full((K, K), .5 / (K - 1)); np.fill_diagonal(T, .5)
    for _ in range(iters):
        Q = P * T[:, g].T; Q /= Q.sum(1, keepdims=True) + 1e-12
        N = np.zeros((K, K)); np.add.at(N.T, g, Q)            # N[c, j] = sum_i q_i(c) [g_i = j]
        A = N + prior_off / K + np.eye(K) * prior_diag
        T = A / A.sum(1, keepdims=True)
    Q = P * T[:, g].T; Q /= Q.sum(1, keepdims=True) + 1e-12
    return T, Q

def fit(train_df, audio_dir, feat_dir):
    ids = list(train_df.id); b = F._X(ids, audio_dir, feat_dir)
    scalers = [(StandardScaler().fit(b[n]), 1.0) for n in F.CFG["blocks"]]; A = F._mat(b, scalers)
    y = np.array([F.CIDX[l] for l in train_df.label]); v = train_df.checked.values == 1; u = ~v
    w0 = np.where(v, 1.0, CFG["w_lr"]); P = np.zeros((len(y), 41))
    for tr, te in StratifiedKFold(4, shuffle=True, random_state=1).split(A, y):
        m = LogisticRegression(C=F.CFG["C"], max_iter=500).fit(A[tr], y[tr], sample_weight=w0[tr])
        P[np.ix_(te, m.classes_)] = m.predict_proba(A[te])
    T, Q = em_T(P[u], y[u], CFG["em_iters"], CFG["prior_diag"], CFG["prior_off"])
    STATS.update(noise_rate=float(1 - Q[np.arange(u.sum()), y[u]].mean()), T_diag_mean=float(np.diag(T).mean()))
    # expanded soft-label training set for LogReg
    ui = np.flatnonzero(u); top = np.argsort(-Q, 1)[:, :CFG["topk"]]
    rows = [np.flatnonzero(v)]; labs = [y[v]]; ws = [np.ones(v.sum())]
    for k in range(CFG["topk"]):
        rows.append(ui); labs.append(top[:, k]); ws.append(CFG["w_lr"] * CFG["lam"] * Q[np.arange(len(ui)), top[:, k]])
    R, Y, W = np.concatenate(rows), np.concatenate(labs), np.concatenate(ws)
    lr = LogisticRegression(C=F.CFG["C"], max_iter=2000).fit(A[R], Y, sample_weight=W)
    yhat = y.copy(); yhat[ui] = top[:, 0]; conf = np.ones(len(y)); conf[ui] = Q[np.arange(len(ui)), top[:, 0]]
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=F.CFG["shrink"], n_components=F.CFG["ncomp"]).fit(A, yhat)
    Z = lda.transform(A); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    wk = np.where(v, 1.0, CFG["w_knn"] * conf)
    F._S.update(cols=b["CLIP_cols"], scalers=scalers, lr=lr, lda=lda, Z=Z, y=yhat, wk=wk)
    print(f"    [emT] est. noise rate on unverified {STATS['noise_rate']:.3f}, mean diag(T) {STATS['T_diag_mean']:.3f}", flush=True)

predict_proba = F.predict_proba
