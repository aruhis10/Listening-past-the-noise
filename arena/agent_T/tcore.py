"""Agent T core: F's LR + LDA-kNN model on matrices, plus transductive extensions that use the
unlabelled prediction set U (label spreading on a kNN graph, pseudo-label refits, transductive scaler/LDA)."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

BLOCKS = ['CLIP', 'D', 'MOD', 'MF40', 'TEMP', 'HP']
BASE = dict(C=0.05, w_lr=0.05, w_knn=0.03, k=100, temp=0.1, shrink=0.3, ncomp=40, mix=0.5)


def scale(btr, bu, trans=False):
    out_tr, out_u = [], []
    for n in BLOCKS:
        sc = StandardScaler().fit(np.vstack([btr[n], bu[n]]) if trans else btr[n])
        out_tr.append(np.clip(sc.transform(btr[n]), -6, 6))
        out_u.append(np.clip(sc.transform(bu[n]), -6, 6))
    return np.hstack(out_tr), np.hstack(out_u)


def _norm(Z):
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def fit_lr(A, y, w, C, warm=None):
    m = LogisticRegression(C=C, max_iter=2000, warm_start=warm is not None)
    if warm is not None:
        m.coef_, m.intercept_, m.classes_ = warm.coef_.copy(), warm.intercept_.copy(), warm.classes_
    m.fit(A, y, sample_weight=w)
    return m


def lr_proba(m, A):
    P = np.zeros((len(A), 41))
    P[:, m.classes_] = m.predict_proba(A)
    return P


def fit_lda(A, y, cfg=BASE):
    return LinearDiscriminantAnalysis(solver='eigen', shrinkage=cfg['shrink'],
                                      n_components=cfg['ncomp']).fit(A, y)


def onehot(y):
    Y = np.zeros((len(y), 41))
    Y[np.arange(len(y)), y] = 1
    return Y


def knn(Zq, Zr, Yr, wr, k, temp, self_offset=None):
    """Zq (n,d), Zr (m,d) unit rows; Yr (m,41) soft labels; wr (m,) weights.
    self_offset: if given, query row i is reference row self_offset+i and is excluded."""
    S = Zq @ Zr.T
    if self_offset is not None:
        S[np.arange(len(Zq)), self_offset + np.arange(len(Zq))] = -np.inf
    k = min(k, S.shape[1] - 1)
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    s = np.take_along_axis(S, nn, 1)
    W = wr[nn] * np.exp((s - 1) / temp)
    P = np.einsum('nk,nkc->nc', W, Yr[nn])
    return P / (P.sum(1, keepdims=True) + 1e-300)


def run(btr, y, v, bu, T=None, cfg=BASE):
    """Return dict of probability matrices for U (rows of bu). T = transduction config (None = baseline)."""
    T = T or {}
    A, Au = scale(btr, bu, trans=T.get('trans_scaler', False))
    w = np.where(v, 1.0, cfg['w_lr'])
    wk = np.where(v, 1.0, cfg['w_knn'])
    lr = fit_lr(A, y, w, cfg['C'])
    P1 = lr_proba(lr, Au)
    lda = fit_lda(A, y, cfg)
    Z, Zu = _norm(lda.transform(A)), _norm(lda.transform(Au))
    Ytr = onehot(y)
    P2 = knn(Zu, Z, Ytr, wk, cfg['k'], cfg['temp'])
    P = cfg['mix'] * P1 + (1 - cfg['mix']) * P2
    out = {'base': P, 'lr0': P1, 'knn0': P2}
    if not T:
        return out
    for r in range(T.get('rounds', 1)):
        conf, lab = P.max(1), P.argmax(1)
        if T.get('pl_w', 0) > 0:  # pseudo-label refit of LR (optionally LDA)
            keep = conf >= T.get('tau', 0.0)
            wu = T['pl_w'] * (conf[keep] if T.get('conf_w', True) else 1.0)
            A2 = np.vstack([A, Au[keep]])
            y2 = np.concatenate([y, lab[keep]])
            lr2 = fit_lr(A2, y2, np.concatenate([w, wu]), cfg['C'], warm=lr)
            P1 = lr_proba(lr2, Au)
            if T.get('pl_lda', False):
                lda2 = fit_lda(A2, y2, cfg)
                Z, Zu = _norm(lda2.transform(A)), _norm(lda2.transform(Au))
        if T.get('ls_w', 0) > 0:  # label spreading: U joins kNN reference with current soft labels
            Yu = P ** T.get('sharp', 1.0)
            Yu /= Yu.sum(1, keepdims=True)
            Zr, Yr = np.vstack([Z, Zu]), np.vstack([Ytr, Yu])
            wr = np.concatenate([wk, T['ls_w'] * (conf if T.get('ls_conf', False) else np.ones(len(Zu)))])
            P2 = knn(Zu, Zr, Yr, wr, cfg['k'], cfg['temp'], self_offset=len(Z))
        elif T.get('pl_lda', False):
            P2 = knn(Zu, Z, Ytr, wk, cfg['k'], cfg['temp'])
        P = cfg['mix'] * P1 + (1 - cfg['mix']) * P2
        out[f'r{r+1}'] = P
        out[f'lr{r+1}'] = P1
        out[f'knn{r+1}'] = P2
    out['final'] = P
    return out
