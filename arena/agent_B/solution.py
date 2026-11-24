"""Agent B: frame-level encodings (soft bag-of-audio-words + GMM Fisher vectors)
on top of per-frame log-mel/MFCC, concatenated with clip stats; noisy-label-weighted
logistic regression.  Classical ML only, n_jobs<=2, fixed seeds."""
import os, sys
import numpy as np, pandas as pd
import scipy.sparse as sp
from threadpoolctl import threadpool_limits
threadpool_limits(2)
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

CLASSES = [f"C{i:02d}" for i in range(1, 42)]
CIDX = {c: i for i, c in enumerate(CLASSES)}
SEED = 0
CFG = dict(K=256, G=64, PCA_D=40, W_UNVER=0.1, C=1.0, SOFT=5, USE_FV=True, USE_BOW=True,
           USE_CLIP=True, MAX_FR=60000,
           BOW_SCALE=2.0, FV_SCALE=3.0, CLIP_SCALE=0.15)

_CACHE = {}
_STATE = {}


def _desc(path):
    """Per-frame descriptor (T, D): 32 pooled log-mel bands (relative to clip max),
    MFCC 1..19, c0 relative, delta MFCC."""
    a = np.load(path).astype(np.float32)
    mel = a[:, :128]
    mfcc = a[:, 128:]
    mx = mel.max()
    mel32 = mel.reshape(len(a), 32, 4).mean(2) - mx
    # drop near-silent frames (keep at least a few)
    fe = mel.max(1)
    keep = fe > mx - 60
    if keep.sum() < 3:
        keep[:] = True
    m = mfcc.copy()
    m[:, 0] = m[:, 0] - m[:, 0].max()
    if len(m) >= 3:
        d = np.gradient(m, axis=0)
    else:
        d = np.zeros_like(m)
    X = np.hstack([mel32, m, d])[keep]
    return X.astype(np.float32)


def _load_many(ids, feat_dir):
    paths = [os.path.join(feat_dir, "frames", i + ".npy") for i in ids]
    todo = [p for p in paths if p not in _CACHE]
    if todo:
        res = Parallel(n_jobs=2, backend="threading")(delayed(_desc)(p) for p in todo)
        for p, r in zip(todo, res):
            _CACHE[p] = r
    return [_CACHE[p] for p in paths]


def _clip_feats(ids, feat_dir):
    key = ("clip", os.path.abspath(feat_dir))
    if key not in _CACHE:
        _CACHE[key] = pd.read_csv(os.path.join(feat_dir, "clip_features.csv")).set_index("id")
    df = _CACHE[key].loc[list(ids)]
    X = df.values.astype(np.float64)
    X[:, 0] = np.log(X[:, 0] + 1e-3)  # duration -> log
    return np.nan_to_num(X)


def _encode(frames):
    """Batch-encode all clips: stack frames, compute per-frame soft assignments / FV stats in
    chunks, then sum per clip with np.add.reduceat."""
    st = _STATE
    lens = np.array([len(F) for F in frames])
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    A = st["sc"].transform(np.vstack(frames)).astype(np.float32)
    feats = []
    if CFG["USE_BOW"]:
        C = st["km"].cluster_centers_.astype(np.float32)
        cn = (C ** 2).sum(1)
        K = len(C); s = CFG["SOFT"]
        IDX = np.zeros((len(A), s), np.int32); W = np.zeros((len(A), s), np.float32)
        for i in range(0, len(A), 50000):
            Z = A[i:i + 50000]
            d2 = cn[None] - 2 * Z @ C.T
            idx = np.argpartition(d2, s, axis=1)[:, :s]
            dd = np.take_along_axis(d2, idx, 1)
            w = np.exp(-(dd - dd.min(1, keepdims=True)) / st["bw"])
            W[i:i + 50000] = w / w.sum(1, keepdims=True)
            IDX[i:i + 50000] = idx
        h = np.array([np.bincount(IDX[a0:a0 + l].ravel(), W[a0:a0 + l].ravel(), K) / l
                      for a0, l in zip(starts, lens)])
        feats.append(np.sqrt(h) * CFG["BOW_SCALE"])
    if CFG["USE_FV"]:
        g = st["gmm"]
        Y = st["pca"].transform(A).astype(np.float64)
        mu, var, wt = g.means_, g.covariances_, g.weights_
        G = len(wt); D = Y.shape[1]
        n = len(frames)
        Y = Y.astype(np.float32)
        GAM = np.vstack([g.predict_proba(Y[i:i + 20000]) for i in range(0, len(Y), 20000)]).astype(np.float32)
        s0 = np.zeros((n, G)); s1 = np.zeros((n, G, D)); s2 = np.zeros((n, G, D))
        for c, (a0, l) in enumerate(zip(starts, lens)):
            gg = GAM[a0:a0 + l]; yy = Y[a0:a0 + l]
            s0[c] = gg.sum(0); s1[c] = gg.T @ yy; s2[c] = gg.T @ (yy * yy)
        del GAM
        T = lens[:, None, None].astype(np.float64)
        sig = np.sqrt(var)[None]
        gm = (s1 - s0[:, :, None] * mu[None]) / sig / (T * np.sqrt(wt)[None, :, None])
        gv = ((s2 - 2 * s1 * mu[None] + s0[:, :, None] * mu[None] ** 2) / var[None]
              - s0[:, :, None]) / (T * np.sqrt(2 * wt)[None, :, None])
        fv = np.concatenate([gm.reshape(n, -1), gv.reshape(n, -1)], 1)
        fv = np.sign(fv) * np.sqrt(np.abs(fv))
        fv /= np.linalg.norm(fv, axis=1, keepdims=True) + 1e-12
        feats.append(fv * CFG["FV_SCALE"])
    return np.hstack(feats)


def _features(ids, audio_dir, feat_dir):
    frames = _load_many(ids, feat_dir)
    parts = []
    if CFG["USE_BOW"] or CFG["USE_FV"]:
        parts.append(_encode(frames))
    if CFG["USE_CLIP"]:
        parts.append(_STATE["clip_sc"].transform(_clip_feats(ids, feat_dir)) * _STATE["clip_scale"])
    return np.hstack(parts)


def fit(train_df, audio_dir, feat_dir):
    rng = np.random.RandomState(SEED)
    ids = list(train_df.id)
    frames = _load_many(ids, feat_dir)
    # subsample frames for codebooks
    per = max(5, CFG["MAX_FR"] // len(frames) * 2)
    samp = []
    for F in frames:
        if len(F) > per:
            F = F[rng.choice(len(F), per, replace=False)]
        samp.append(F)
    S = np.vstack(samp)
    if len(S) > CFG["MAX_FR"]:
        S = S[rng.choice(len(S), CFG["MAX_FR"], replace=False)]
    sc = StandardScaler().fit(S)
    Z = sc.transform(S)
    _STATE["sc"] = sc
    if CFG["USE_BOW"]:
        km = MiniBatchKMeans(CFG["K"], random_state=SEED, batch_size=4096, n_init=3).fit(Z)
        _STATE["km"] = km
        d = km.transform(Z[:5000]) ** 2
        _STATE["bw"] = float(np.median(np.sort(d, 1)[:, 1] - np.sort(d, 1)[:, 0])) + 1e-6
    if CFG["USE_FV"]:
        pca = PCA(CFG["PCA_D"], whiten=True, random_state=SEED).fit(Z)
        _STATE["pca"] = pca
        Y = pca.transform(Z[:30000])
        _STATE["gmm"] = GaussianMixture(CFG["G"], covariance_type="diag", max_iter=50,
                                        random_state=SEED, reg_covar=1e-3).fit(Y)
    if CFG["USE_CLIP"]:
        Xc = _clip_feats(ids, feat_dir)
        _STATE["clip_sc"] = StandardScaler().fit(Xc)
        _STATE["clip_scale"] = CFG["CLIP_SCALE"]
    X = _features(ids, audio_dir, feat_dir)
    y = np.array([CIDX[l] for l in train_df.label])
    w = np.where(train_df.checked.values == 1, 1.0, CFG["W_UNVER"])
    clf = LogisticRegression(C=CFG["C"], max_iter=300)
    clf.fit(X, y, sample_weight=w)
    _STATE["clf"] = clf


def predict_proba(ids, audio_dir, feat_dir):
    X = _features(list(ids), audio_dir, feat_dir)
    clf = _STATE["clf"]
    p = clf.predict_proba(X)
    out = np.zeros((len(ids), 41))
    out[:, clf.classes_] = p
    return out
