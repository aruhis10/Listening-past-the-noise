"""Agent D: kernel/metric methods + ensembling.

Features: 590 precomputed clip stats (log-duration) + 323 frame-derived log-mel stats
(loudness-normalised 64-band log-mel mean/std/active-mean/p95/|delta|, energy shape, log #frames).
Models (trained on all rows; verified weight 1, unverified weight small):
  1. Multinomial logistic regression (C=0.05, unverified w=0.05) on standardised features.
  2. Shrinkage-LDA (40-dim discriminant space) -> cosine-similarity weighted kNN (k=100,
     unverified w=0.03, softmax temperature 0.1).
Final: arithmetic mean of the two probability matrices.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sandbox'))
CLASSES = [f"C{i:02d}" for i in range(1, 42)]
CIDX = {c: i for i, c in enumerate(CLASSES)}

W_LR, C_LR = 0.05, 0.05
W_KNN, K_NN, TEMP, SHRINK, NCOMP = 0.03, 100, 0.1, 0.3, 40

_S = {}


def _frame_feats(ids, feat_dir):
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


def _features(ids, feat_dir):
    F = pd.read_csv(os.path.join(feat_dir, 'clip_features.csv')).set_index('id').loc[list(ids)]
    X = F.values.astype(np.float64)
    j = list(F.columns).index('duration')
    X[:, j] = np.log(np.maximum(X[:, j], 1e-3))
    X = np.hstack([X, _frame_feats(ids, feat_dir)])
    return np.nan_to_num(X)


def fit(train_df, audio_dir, feat_dir):
    ids = list(train_df.id)
    X = _features(ids, feat_dir)
    y = np.array([CIDX[l] for l in train_df.label])
    v = train_df.checked.values == 1
    sc = StandardScaler().fit(X)
    A = np.clip(sc.transform(X), -6, 6)
    lr = LogisticRegression(C=C_LR, max_iter=2000).fit(A, y, sample_weight=np.where(v, 1.0, W_LR))
    lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=SHRINK, n_components=NCOMP).fit(A, y)
    Z = lda.transform(A)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    _S.update(sc=sc, lr=lr, lda=lda, Z=Z, y=y, wk=np.where(v, 1.0, W_KNN))


def predict_proba(ids, audio_dir, feat_dir):
    B = np.clip(_S['sc'].transform(_features(list(ids), feat_dir)), -6, 6)
    lr = _S['lr']
    P1 = np.zeros((len(B), 41)); P1[:, lr.classes_] = lr.predict_proba(B)
    Zb = _S['lda'].transform(B)
    Zb /= np.linalg.norm(Zb, axis=1, keepdims=True) + 1e-12
    S = Zb @ _S['Z'].T
    nn = np.argpartition(-S, K_NN, axis=1)[:, :K_NN]
    P2 = np.zeros((len(B), 41))
    for i in range(len(B)):
        j = nn[i]
        np.add.at(P2[i], _S['y'][j], _S['wk'][j] * np.exp(S[i, j] / TEMP))
    P2 /= P2.sum(1, keepdims=True)
    P = 0.5 * P1 + 0.5 * P2
    return P / P.sum(1, keepdims=True)
