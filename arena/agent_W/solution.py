"""Agent W: window-level LogRegs + agent-D clip-level models, blended.

Windows: frame array cut into 130-frame (~3 s) windows, 50% overlap (short clips -> 1 window).
Per-window 360-d features (wfeat.py): loudness-normalised (clip max) 32-band log-mel mean/std/max/
window-relative mean, MFCC mean/std, |dMFCC| mean, dMFCC/ddMFCC std, 6x10 2-D DCT of the time-resampled
log-mel patch, energy/flux stats, plus clip context (log duration, clip 32-band mean/std).
Windows inherit clip label and weight (verified 1, unverified 0.05).
  wplain: multinomial LogReg (C=0.05) on window features.
  wctx:   same, with agent D's standardised 913-d clip vector appended to every window.
Clip prob = arithmetic mean of window probs.
Clip models (agent D's code): LogReg C=0.05 and LDA(all rows)->cosine kNN k=100.
Final: 1.5*D_lr + 1.0*D_knn + 1.0*wctx + 0.5*wplain, renormalised.
"""
import os, sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '2')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

_H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _H)
from wfeat import window_feats

CLASSES = [f"C{i:02d}" for i in range(1, 42)]
CIDX = {c: i for i, c in enumerate(CLASSES)}

WIN = 130
WW_LR, WC_LR = 0.05, 0.05   # window LogRegs: unverified weight, C
D_W_LR, D_C_LR, D_W_KNN, D_K = 0.05, 0.05, 0.03, 100
TEMP, SHRINK, NCOMP = 0.1, 0.3, 40
BLEND = dict(dlr=1.5, dknn=1.0, wctx=1.0, wplain=0.5)

_S = {}


# ---------------- features ----------------
def _win_one(path):
    return window_feats(np.load(path), win=WIN, hop=WIN // 2)


def _window_features(ids, feat_dir):
    paths = [os.path.abspath(os.path.join(feat_dir, 'frames', i + '.npy')) for i in ids]
    R = Parallel(n_jobs=2, batch_size=64)(delayed(_win_one)(p) for p in paths)
    X = np.vstack([r[0] for r in R]).astype(np.float64)
    G = np.concatenate([np.full(len(r[0]), k) for k, r in enumerate(R)])
    return np.nan_to_num(X), G


def _d_frame_feats(ids, feat_dir):
    out = []
    for i in ids:
        Fm = np.load(os.path.join(feat_dir, 'frames', i + '.npy')).astype(np.float32)
        M = Fm[:, :128]
        M = M - M.max()
        M = M.reshape(len(M), 64, 2).mean(2)
        E = M.mean(1)
        act = E >= np.percentile(E, 50) if len(E) > 3 else np.ones(len(E), bool)
        dM = np.abs(np.diff(M, axis=0)).mean(0) if len(M) > 1 else np.zeros(64)
        out.append(np.concatenate([M.mean(0), M.std(0), M[act].mean(0), np.percentile(M, 95, 0), dM,
                                   [E.std(), np.mean(E > E.max() - 20), np.log(len(M))]]))
    return np.array(out, dtype=np.float64)


def _clip_features(ids, feat_dir, cols=None):
    F = pd.read_csv(os.path.join(feat_dir, 'clip_features.csv')).set_index('id')
    if cols is None:
        cols = list(F.columns)
    F = F.loc[list(ids), cols]  # pinned column order
    X = F.values.astype(np.float64)
    j = cols.index('duration')
    X[:, j] = np.log(np.maximum(X[:, j], 1e-3))
    X = np.hstack([X, _d_frame_feats(ids, feat_dir)])
    return np.nan_to_num(X), cols


# ---------------- models ----------------
def _fit_pair(A, y, v, w_lr, c_lr, w_knn, max_iter, scale=None):
    scale = np.ones(len(A)) if scale is None else scale
    lr = LogisticRegression(C=c_lr, max_iter=max_iter, tol=1e-3).fit(A, y, sample_weight=np.where(v, 1.0, w_lr) * scale)
    lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=SHRINK, n_components=NCOMP).fit(A, y)
    Z = lda.transform(A)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    return dict(lr=lr, lda=lda, Z=Z, y=y, wk=np.where(v, 1.0, w_knn) * scale)


def _pred_pair(m, B, k):
    lr = m['lr']
    P1 = np.zeros((len(B), 41)); P1[:, lr.classes_] = lr.predict_proba(B)
    Zb = m['lda'].transform(B)
    Zb /= np.linalg.norm(Zb, axis=1, keepdims=True) + 1e-12
    P2 = np.zeros((len(B), 41))
    for s in range(0, len(B), 512):
        S = Zb[s:s + 512] @ m['Z'].T
        nn = np.argpartition(-S, k, axis=1)[:, :k]
        for r in range(len(S)):
            j = nn[r]
            np.add.at(P2[s + r], m['y'][j], m['wk'][j] * np.exp(S[r, j] / TEMP))
    P2 /= P2.sum(1, keepdims=True)
    return P1, P2


def _agg_log(P, G, n):
    out = np.zeros((n, 41))
    np.add.at(out, G, np.log(np.clip(P, 1e-6, 1)))
    out /= np.bincount(G, minlength=n)[:, None]
    out = np.exp(out - out.max(1, keepdims=True))
    return out / out.sum(1, keepdims=True)


def _agg_mean(P, G, n):
    out = np.zeros((n, 41))
    np.add.at(out, G, P)
    return out / out.sum(1, keepdims=True)


def fit(train_df, audio_dir, feat_dir):
    ids = list(train_df.id)
    y = np.array([CIDX[l] for l in train_df.label])
    v = train_df.checked.values == 1
    # clip model (agent D)
    Xc, cols = _clip_features(ids, feat_dir)
    scc = StandardScaler().fit(Xc)
    Ac = np.clip(scc.transform(Xc), -6, 6)
    mc = _fit_pair(Ac, y, v, D_W_LR, D_C_LR, D_W_KNN, 2000)
    # window models: plain window features, and window features + clip context (D features)
    Xw, G = _window_features(ids, feat_dir)
    yw, ww = y[G], np.where(v[G], 1.0, WW_LR)
    scw = StandardScaler().fit(Xw)
    Aw = np.clip(scw.transform(Xw), -6, 6)
    lrp = LogisticRegression(C=WC_LR, max_iter=300, tol=1e-3).fit(Aw, yw, sample_weight=ww)
    Xx = np.hstack([Xw, Ac[G]])
    scx = StandardScaler().fit(Xx)
    Ax = np.clip(scx.transform(Xx), -6, 6)
    lrx = LogisticRegression(C=WC_LR, max_iter=300, tol=1e-3).fit(Ax, yw, sample_weight=ww)
    _S.update(scw=scw, lrp=lrp, scx=scx, lrx=lrx, scc=scc, mc=mc, cols=cols, dimw=Xw.shape[1])


def _lr_proba(lr, B):
    P = np.zeros((len(B), 41)); P[:, lr.classes_] = lr.predict_proba(B)
    return P


def predict_proba(ids, audio_dir, feat_dir):
    ids = list(ids)
    Xc, _ = _clip_features(ids, feat_dir, _S['cols'])
    Bc = np.clip(_S['scc'].transform(Xc), -6, 6)
    P = {}
    P['dlr'], P['dknn'] = _pred_pair(_S['mc'], Bc, D_K)
    Xw, G = _window_features(ids, feat_dir)
    assert Xw.shape[1] == _S['dimw']
    n = len(ids)
    P['wplain'] = _agg_mean(_lr_proba(_S['lrp'], np.clip(_S['scw'].transform(Xw), -6, 6)), G, n)
    Xx = np.hstack([Xw, Bc[G]])
    P['wctx'] = _agg_mean(_lr_proba(_S['lrx'], np.clip(_S['scx'].transform(Xx), -6, 6)), G, n)
    out = sum(BLEND[k] * P[k] for k in BLEND)
    return out / out.sum(1, keepdims=True)
