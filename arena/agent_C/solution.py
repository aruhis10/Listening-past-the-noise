"""Agent C - noisy-label learning on clip features.

Pipeline (all recomputed inside fit):
  1. Standardised 590 clip features (log-duration), multinomial LogReg.
  2. Cross-validated OOF probabilities on ALL training rows (verified weight 1, unverified weight W_UNV).
  3. Noise-aware soft targets for unverified rows (Reed-style soft bootstrapping):
         q = BETA * onehot(given) + (1-BETA) * p_oof
     verified rows keep their hard label.
  4. Final LogReg trained on the soft targets (row expansion with probability weights).
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

CLASSES = [f"C{i:02d}" for i in range(1, 42)]
CIDX = {c: i for i, c in enumerate(CLASSES)}

W_UNV = 0.3      # weight of unverified rows in the OOF (noise-estimation) model
W_UNV2 = 0.3     # weight of unverified rows in the final model
BETA = 0.6       # trust in the given label
C_REG = 0.05
K_IN = 4
SOFT = True
CW_POW = 1.0     # class-balance exponent on the weighted class counts


def _cw(y, W):
    cnt = np.maximum(np.bincount(y, weights=W, minlength=41), 1e-6)
    return W * (cnt.mean() / cnt[y]) ** CW_POW

_state = {}


def _load_X(feat_dir, ids):
    df = pd.read_csv(os.path.join(feat_dir, "clip_features.csv")).set_index("id").loc[list(ids)]
    X = df.values.astype(np.float64)
    j = list(df.columns).index("duration")
    X[:, j] = np.log(np.maximum(X[:, j], 1e-3))
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), list(df.columns)


def _lr(A, yv, wv):
    m = LogisticRegression(C=C_REG, max_iter=200, tol=1e-3)
    m.fit(A, yv, sample_weight=wv)
    return m


def _full(m, A):
    P = np.zeros((len(A), 41))
    P[:, m.classes_] = m.predict_proba(A)
    return P


def _soft_rows(A, Y, W, topk=4, thr=0.03):
    idx = np.argsort(-Y, 1)[:, :topk]
    R, ys, ws = [], [], []
    for k in range(topk):
        c = idx[:, k]
        pw = Y[np.arange(len(c)), c]
        keep = pw > thr
        R.append(A[keep]); ys.append(c[keep]); ws.append(W[keep] * pw[keep])
    return np.vstack(R), np.concatenate(ys), np.concatenate(ws)


def fit(train_df, audio_dir, feat_dir):
    X, cols = _load_X(feat_dir, train_df.id)
    sc = StandardScaler().fit(X)
    A = sc.transform(X)
    y = train_df.label.map(CIDX).values
    ver = train_df.checked.values == 1
    n = len(y)
    Y0 = np.eye(41)[y]
    if SOFT:
        W = _cw(y, np.where(ver, 1.0, W_UNV))
        P = np.zeros((n, 41))
        for a_, b_ in StratifiedKFold(K_IN, shuffle=True, random_state=0).split(A, y):
            P[b_] = _full(_lr(A[a_], y[a_], W[a_]), A[b_])
        Q = BETA * Y0 + (1 - BETA) * P
        Q[ver] = Y0[ver]
        Ar, yr, wr = _soft_rows(A, Q, _cw(y, np.where(ver, 1.0, W_UNV2)))
        m = _lr(Ar, yr, wr)
    else:
        m = _lr(A, y, _cw(y, np.where(ver, 1.0, W_UNV2)))
    _state.update(sc=sc, m=m, cols=cols)


def predict_proba(ids, audio_dir, feat_dir):
    X, cols = _load_X(feat_dir, ids)
    assert cols == _state["cols"]
    return _full(_state["m"], _state["sc"].transform(X))
