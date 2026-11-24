"""Agent S: multi-codebook frame encodings (soft BoAW K=128/256/512 + improved Fisher vector GMM-128)
on a richer frame descriptor (64 rel-log-mel, MFCC, dMFCC, ddMFCC) + clip/frame stats (agent D block),
noisy-label-weighted LogReg + LDA-kNN blend, then transductive self-training on the query clips.
Classical ML only, <=2 threads, fixed seeds."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
threadpool_limits(2)
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

CLASSES = [f"C{i:02d}" for i in range(1, 42)]
CIDX = {c: i for i, c in enumerate(CLASSES)}
SEED = 0
CFG = dict(KS=(256, 512), G=64, PCA_D=40, SOFT=5, MAX_FR=80000, GMM_FR=40000,
           BOW_SCALE=1.2, FV_SCALE=3.0, STAT_SCALE=0.15,
           W_UNVER=0.1, C=1.0,
           # D-style stat model
           W_LR2=0.05, C_LR2=0.05, W_KNN=0.03, K_NN=100, TEMP=0.1,
           BLEND=(0.3, 0.3, 0.4),
           # self-training
           ST=True, ST_TAU=0.5, ST_W=0.3, ST_ROUNDS=1)

_CACHE = {}
_STATE = {}


# ---------------------------------------------------------------- frame descriptors
def _desc(path):
    a = np.load(path).astype(np.float32)
    mel = a[:, :128]; mfcc = a[:, 128:]
    mx = mel.max()
    mel64 = mel.reshape(len(a), 64, 2).mean(2) - mx
    fe = mel.max(1)
    keep = fe > mx - 60
    if keep.sum() < 3:
        keep[:] = True
    m = mfcc.copy()
    m[:, 0] = m[:, 0] - m[:, 0].max()
    if len(m) >= 3:
        d = np.gradient(m, axis=0); dd = np.gradient(d, axis=0)
    else:
        d = np.zeros_like(m); dd = np.zeros_like(m)
    X = np.hstack([mel64, m, d, dd])[keep]
    return X.astype(np.float32)


def _stat(path):
    """agent D frame-stat block (323-d)."""
    Fm = np.load(path).astype(np.float32)
    M = Fm[:, :128]; M = M - M.max()
    M = M.reshape(len(M), 64, 2).mean(2)
    E = M.mean(1)
    act = E >= np.percentile(E, 50) if len(E) > 3 else np.ones(len(E), bool)
    dM = np.abs(np.diff(M, axis=0)).mean(0) if len(M) > 1 else np.zeros(64)
    return np.concatenate([M.mean(0), M.std(0), M[act].mean(0), np.percentile(M, 95, 0), dM,
                           [E.std(), np.mean(E > E.max() - 20), np.log(len(M))]])


def _load(path):
    return _desc(path), _stat(path)


def _load_many(ids, feat_dir):
    paths = [os.path.abspath(os.path.join(feat_dir, "frames", i + ".npy")) for i in ids]
    todo = [p for p in paths if p not in _CACHE]
    if todo:
        res = Parallel(n_jobs=2, backend="threading")(delayed(_load)(p) for p in todo)
        for p, r in zip(todo, res):
            _CACHE[p] = r
    return [_CACHE[p][0] for p in paths], np.array([_CACHE[p][1] for p in paths])


def _clip_feats(ids, feat_dir):
    key = ("clip", os.path.abspath(feat_dir))
    if key not in _CACHE:
        _CACHE[key] = pd.read_csv(os.path.join(feat_dir, "clip_features.csv")).set_index("id")
    df = _CACHE[key]
    if "cols" in _STATE:
        df = df[_STATE["cols"]]           # pinned column order from fit
    X = df.loc[list(ids)].values.astype(np.float64)
    j = list(df.columns).index("duration")
    X[:, j] = np.log(np.maximum(X[:, j], 1e-3))
    return np.nan_to_num(X)


# ---------------------------------------------------------------- encoders
def _fit_codebooks(frames):
    rng = np.random.RandomState(SEED)
    per = max(5, CFG["MAX_FR"] // len(frames) * 2)
    samp = [F[rng.choice(len(F), per, replace=False)] if len(F) > per else F for F in frames]
    S = np.vstack(samp)
    if len(S) > CFG["MAX_FR"]:
        S = S[rng.choice(len(S), CFG["MAX_FR"], replace=False)]
    sc = StandardScaler().fit(S)
    Z = sc.transform(S).astype(np.float32)
    st = dict(sc=sc, km=[], bw=[])
    for K in CFG["KS"]:
        km = MiniBatchKMeans(K, random_state=SEED, batch_size=4096, n_init=1).fit(Z)
        d = np.sort(km.transform(Z[:5000]) ** 2, 1)
        st["km"].append(km.cluster_centers_.astype(np.float32))
        st["bw"].append(float(np.median(d[:, 1] - d[:, 0])) + 1e-6)
    if CFG["G"]:
        pca = PCA(CFG["PCA_D"], whiten=True, random_state=SEED).fit(Z)
        Y = pca.transform(Z[:CFG["GMM_FR"]])
        st["pca"] = pca
        st["gmm"] = GaussianMixture(CFG["G"], covariance_type="diag", max_iter=50,
                                    random_state=SEED, reg_covar=1e-3).fit(Y)
    return st


def _encode(frames, st):
    """returns dict of blocks: bow<K> (sqrt soft histograms), fv (improved Fisher vector)."""
    lens = np.array([len(F) for F in frames])
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    A = st["sc"].transform(np.vstack(frames)).astype(np.float32)
    out = {}
    s = CFG["SOFT"]
    for C, bw in zip(st["km"], st["bw"]):
        K = len(C); cn = (C ** 2).sum(1)
        IDX = np.zeros((len(A), s), np.int32); W = np.zeros((len(A), s), np.float32)
        for i in range(0, len(A), 40000):
            Z = A[i:i + 40000]
            d2 = cn[None] - 2 * Z @ C.T
            idx = np.argpartition(d2, s, axis=1)[:, :s]
            dd = np.take_along_axis(d2, idx, 1)
            w = np.exp(-(dd - dd.min(1, keepdims=True)) / bw)
            W[i:i + 40000] = w / w.sum(1, keepdims=True); IDX[i:i + 40000] = idx
        h = np.array([np.bincount(IDX[a0:a0 + l].ravel(), W[a0:a0 + l].ravel(), K) / l
                      for a0, l in zip(starts, lens)])
        out[f"bow{K}"] = np.sqrt(h)
    if "gmm" in st:
        g = st["gmm"]
        Y = st["pca"].transform(A).astype(np.float32)
        mu, var, wt = g.means_, g.covariances_, g.weights_
        G = len(wt); D = Y.shape[1]; n = len(frames)
        s0 = np.zeros((n, G)); s1 = np.zeros((n, G, D)); s2 = np.zeros((n, G, D))
        bounds = np.concatenate([starts, [len(Y)]])
        for i in range(0, len(Y), 30000):
            gam = g.predict_proba(Y[i:i + 30000]).astype(np.float32)
            yy = Y[i:i + 30000]
            cid = np.searchsorted(bounds, np.arange(i, i + len(yy)), side="right") - 1
            for c in np.unique(cid):
                m = cid == c
                gg = gam[m]; y_ = yy[m]
                s0[c] += gg.sum(0); s1[c] += gg.T @ y_; s2[c] += gg.T @ (y_ * y_)
        T = lens[:, None, None].astype(np.float64)
        gm = (s1 - s0[:, :, None] * mu[None]) / np.sqrt(var)[None] / (T * np.sqrt(wt)[None, :, None])
        gv = ((s2 - 2 * s1 * mu[None] + s0[:, :, None] * mu[None] ** 2) / var[None]
              - s0[:, :, None]) / (T * np.sqrt(2 * wt)[None, :, None])
        fv = np.concatenate([gm.reshape(n, -1), gv.reshape(n, -1)], 1)
        fv = np.sign(fv) * np.sqrt(np.abs(fv))
        fv /= np.linalg.norm(fv, axis=1, keepdims=True) + 1e-12
        out["fv"] = fv
    return out


def raw_blocks(ids, feat_dir):
    frames, stat = _load_many(ids, feat_dir)
    blocks = _encode(frames, _STATE["cb"])
    blocks["stat"] = np.hstack([_clip_feats(ids, feat_dir), stat])
    return blocks


# ---------------------------------------------------------------- models
def assemble(blocks, stat_sc):
    """-> (X_enc for LR1, A_stat standardised/clipped)"""
    A = np.clip(stat_sc.transform(blocks["stat"]), -6, 6)
    parts = [blocks[f"bow{K}"] * CFG["BOW_SCALE"] for K in CFG["KS"]]
    if "fv" in blocks:
        parts.append(blocks["fv"] * CFG["FV_SCALE"])
    parts.append(A * CFG["STAT_SCALE"])
    return np.hstack(parts), A


def _lr(X, y, w, C, warm=None):
    clf = LogisticRegression(C=C, max_iter=300, tol=1e-3)
    clf.fit(X, y, sample_weight=w)
    return clf


def _pp(clf, X):
    out = np.zeros((len(X), 41)); out[:, clf.classes_] = clf.predict_proba(X); return out


def base_fit(X1, A, Y, wv, unver):
    """Y: (n,41) soft targets (one-hot for train rows). wv: base weight per row.
    unver: bool array (unverified rows get W_UNVER/W_LR2/W_KNN multipliers)."""
    # expand soft labels into weighted hard rows
    r, c = np.nonzero(Y > 0)
    yw = Y[r, c] * wv[r]
    m = {}
    w1 = yw * np.where(unver[r], CFG["W_UNVER"], 1.0)
    m["lr1"] = _lr(X1[r], c, w1, CFG["C"])
    w2 = yw * np.where(unver[r], CFG["W_LR2"], 1.0)
    m["lr2"] = _lr(A[r], c, w2, CFG["C_LR2"])
    # LDA on true training rows only (hard labels)
    tr = wv >= 1.0
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=0.3, n_components=40).fit(A[tr], Y[tr].argmax(1))
    Z = lda.transform(A[r]); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    m.update(lda=lda, Z=Z, yk=c, wk=yw * np.where(unver[r], CFG["W_KNN"], 1.0))
    return m


def base_predict(m, X1, A):
    P1 = _pp(m["lr1"], X1); P2 = _pp(m["lr2"], A)
    Zb = m["lda"].transform(A); Zb /= np.linalg.norm(Zb, axis=1, keepdims=True) + 1e-12
    S = Zb @ m["Z"].T
    k = min(CFG["K_NN"], S.shape[1] - 1)
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    P3 = np.zeros((len(A), 41))
    for i in range(len(A)):
        j = nn[i]
        np.add.at(P3[i], m["yk"][j], m["wk"][j] * np.exp((S[i, j] - 1) / CFG["TEMP"]))
    P3 /= P3.sum(1, keepdims=True) + 1e-300
    b = CFG["BLEND"]
    P = b[0] * P1 + b[1] * P2 + b[2] * P3
    return P / P.sum(1, keepdims=True), (P1, P2, P3)


def self_train(fit_fn, pred_fn, Xtr, Ytr, wtr, Xq, tau=0.5, wq=0.3, rounds=1, soft=False):
    """Generic transductive self-training.
    fit_fn(X, Y, w) -> model ; pred_fn(model, X) -> (n,41) probs.  X may be a tuple of arrays.
    Query rows whose max prob > tau are added with weight wq * maxprob (label = argmax, or
    the full prob vector if soft=True), the model is refit and the query re-predicted."""
    cat = (lambda a, b: tuple(np.vstack([x, y]) for x, y in zip(a, b))) if isinstance(Xtr, tuple) \
        else (lambda a, b: np.vstack([a, b]))
    sel = (lambda a, i: tuple(x[i] for x in a)) if isinstance(Xtr, tuple) else (lambda a, i: a[i])
    model = fit_fn(Xtr, Ytr, wtr)
    P = pred_fn(model, Xq)
    _STATE["P_base"] = P
    for _ in range(rounds):
        conf = P.max(1); keep = np.where(conf > tau)[0]
        if len(keep) == 0:
            break
        if soft:
            Yq = P[keep] * (P[keep] >= 0.1); Yq /= Yq.sum(1, keepdims=True)
        else:
            Yq = np.eye(41)[P[keep].argmax(1)]
        model = fit_fn(cat(Xtr, sel(Xq, keep)), np.vstack([Ytr, Yq]),
                       np.concatenate([wtr, wq * conf[keep]]))
        P = pred_fn(model, Xq)
    return P


# ---------------------------------------------------------------- contract
def fit(train_df, audio_dir, feat_dir):
    ids = list(train_df.id)
    cols = pd.read_csv(os.path.join(feat_dir, "clip_features.csv"), nrows=1).set_index("id").columns
    _STATE["cols"] = list(cols)
    frames, _ = _load_many(ids, feat_dir)
    _STATE["cb"] = _fit_codebooks(frames)
    B = raw_blocks(ids, feat_dir)
    _STATE["stat_sc"] = StandardScaler().fit(B["stat"])
    X1, A = assemble(B, _STATE["stat_sc"])
    y = np.array([CIDX[l] for l in train_df.label])
    _STATE.update(X1=X1, A=A, Y=np.eye(41)[y], unver=train_df.checked.values != 1)


def _make_fns(n_tr_unver):
    def fit_fn(X, Y, w):
        X1, A, U = X
        return base_fit(X1, A, Y, w, U[:, 0] > 0.5)

    def pred_fn(m, X):
        return base_predict(m, X[0], X[1])[0]
    return fit_fn, pred_fn


def predict_proba(ids, audio_dir, feat_dir):
    st = _STATE
    B = raw_blocks(list(ids), feat_dir)
    X1q, Aq = assemble(B, st["stat_sc"])
    fit_fn, pred_fn = _make_fns(None)
    Xtr = (st["X1"], st["A"], st["unver"][:, None].astype(float))
    Xq = (X1q, Aq, np.zeros((len(ids), 1)))
    wtr = np.ones(len(st["Y"]))
    if CFG["ST"]:
        P = self_train(fit_fn, pred_fn, Xtr, st["Y"], wtr, Xq, CFG["ST_TAU"], CFG["ST_W"], CFG["ST_ROUNDS"])
        if os.environ.get("S_DUMP_BASE"):   # experiment hook: keep the pre-self-training prediction
            d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "base_preds"); os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, str(ids[0]) + ".npy"), _STATE["P_base"])
        return P
    return pred_fn(fit_fn(Xtr, st["Y"], wtr), Xq)
