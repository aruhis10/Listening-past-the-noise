"""Agent F (Round 2): agent D's LR + LDA-cosine-kNN on richer features, with agreement-based
reweighting of unverified rows. See REPORT.md."""
import os, sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feats

CLASSES = [f"C{i:02d}" for i in range(1, 42)]
CIDX = {c: i for i, c in enumerate(CLASSES)}

CFG = dict(blocks=['CLIP', 'D', 'MOD', 'MF40', 'TEMP', 'HP'], bscale=False, C=0.05, w_lr=0.05, w_knn=0.03, k=100, temp=0.1,
           shrink=0.3, ncomp=40, agree=False, agree_k=4, agree_top=1, agree_t=0.2, w_hi=0.3, w_lo=0.02,
           agree_knn=False)
_S = {}


def _X(ids, audio_dir, feat_dir, fit_cols=None):
    return feats.blocks(ids, audio_dir, feat_dir, n_jobs=2, cols=fit_cols)


def _mat(b, scalers):
    out = []
    for n, (sc, f) in zip(CFG['blocks'], scalers):
        out.append(np.clip(sc.transform(b[n]), -6, 6) * f)
    return np.hstack(out)


def _agree_weights(A, y, v):
    base = np.where(v, 1.0, CFG['w_lr'])
    oof = np.zeros((len(y), 41))
    for tr, te in StratifiedKFold(CFG['agree_k'], shuffle=True, random_state=1).split(A, y):
        m = LogisticRegression(C=CFG['C'], max_iter=500).fit(A[tr], y[tr], sample_weight=base[tr])
        oof[np.ix_(te, m.classes_)] = m.predict_proba(A[te])
    p = oof[np.arange(len(y)), y]
    rank = (oof > p[:, None]).sum(1)
    agree = (rank < CFG['agree_top']) & (p > CFG['agree_t'])
    return np.where(v, 1.0, np.where(agree, CFG['w_hi'], CFG['w_lo']))


def fit(train_df, audio_dir, feat_dir):
    ids = list(train_df.id)
    b = _X(ids, audio_dir, feat_dir)
    scalers = []
    for n in CFG['blocks']:
        sc = StandardScaler().fit(b[n])
        f = min(np.sqrt(323.0 / b[n].shape[1]), 1.5) if CFG['bscale'] == 'sqrt' else 1.0
        scalers.append((sc, f))
    A = _mat(b, scalers)
    y = np.array([CIDX[l] for l in train_df.label])
    v = train_df.checked.values == 1
    w = _agree_weights(A, y, v) if CFG['agree'] else np.where(v, 1.0, CFG['w_lr'])
    lr = LogisticRegression(C=CFG['C'], max_iter=2000).fit(A, y, sample_weight=w)
    lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=CFG['shrink'], n_components=CFG['ncomp']).fit(A, y)
    Z = lda.transform(A); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    if CFG['agree'] and CFG['agree_knn']:
        wk = np.where(v, 1.0, w * CFG['w_knn'] / CFG['w_lr'])
    else:
        wk = np.where(v, 1.0, CFG['w_knn'])
    _S.update(cols=b['CLIP_cols'], scalers=scalers, lr=lr, lda=lda, Z=Z, y=y, wk=wk)


def predict_proba(ids, audio_dir, feat_dir):
    b = _X(list(ids), audio_dir, feat_dir, fit_cols=_S['cols'])
    Bm = _mat(b, _S['scalers'])
    lr = _S['lr']
    P1 = np.zeros((len(Bm), 41)); P1[:, lr.classes_] = lr.predict_proba(Bm)
    Zb = _S['lda'].transform(Bm); Zb /= np.linalg.norm(Zb, axis=1, keepdims=True) + 1e-12
    S = Zb @ _S['Z'].T
    K = CFG['k']
    nn = np.argpartition(-S, K, axis=1)[:, :K]
    P2 = np.zeros((len(Bm), 41))
    for i in range(len(Bm)):
        j = nn[i]
        np.add.at(P2[i], _S['y'][j], _S['wk'][j] * np.exp(S[i, j] / CFG['temp']))
    P2 /= P2.sum(1, keepdims=True)
    P = 0.5 * P1 + 0.5 * P2
    return P / P.sum(1, keepdims=True)
