"""Transductive label propagation (Group 13 idea) over ALL train + test clips.
Nodes: 5,604 train + 1,592 test (features only; no test labels exist). Seeds: checked training clips (weight 1) and,
optionally, unchecked clips at weight lam * reliability (checked-only teacher rank: 1/.5/.25/.05).
Graph: kNN on cosine similarity in an embedding (PCA-whitened stats, or LDA fit on seed rows), weights exp((s-1)/T),
symmetrised, mutual (reciprocal) edges boosted. Propagation: Zhou et al. label spreading F <- a S F + (1-a) Y.
Evaluation (honest): OOF on the kit folds (held-out verified rows are NOT seeds) and on the 186-clip holdout.
python arena/graph/lp.py [oof|holdout] key=value ..."""
import os, sys, time, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox")); import kit, gate  # noqa

Z0 = np.load(os.path.join(HERE, "_X_all.npz"), allow_pickle=True)
XALL, IDS, NTR = Z0["X"], Z0["ids"], int(Z0["n_train"])
TRAIN = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
POS = {i: k for k, i in enumerate(IDS)}
XS = np.clip((XALL - XALL.mean(0)) / (XALL.std(0) + 1e-9), -6, 6).astype(np.float32)
_X2 = np.load(os.path.join(HERE, "_X2_all.npy"))
XS2 = np.clip((_X2 - _X2.mean(0)) / (_X2.std(0) + 1e-9), -6, 6).astype(np.float32); del _X2
VIEWS = {"F": XS, "C": XS2}
_EXTRA = {"T": "_XT_all.npy", "P": "_XP_all.npy", "V": "_XV_all.npy", "L": "_XL_all.npy"}  # L = band-limited 0-4 kHz (arena/prep/featurize_lp.py)
def _std(A): return np.clip((A - A.mean(0)) / (A.std(0) + 1e-9), -6, 6).astype(np.float32)
def view(name):
    for v in name:
        if v not in VIEWS: VIEWS[v] = _std(np.load(os.path.join(HERE, _EXTRA[v])))
    return np.hstack([VIEWS[v] for v in name]) if len(name) > 1 else VIEWS[name]
YALL = np.full(len(IDS), -1); YALL[:NTR] = TRAIN.label.map(kit.CIDX).values
CHK = np.zeros(len(IDS), bool); CHK[:NTR] = TRAIN.checked.values == 1


_LP_IN_F = None
def lp_in_f_scale():
    """Band-limited (0-4 kHz) F blocks standardised with the ORIGINAL F statistics, so they live in F's feature space."""
    global _LP_IN_F
    if _LP_IN_F is None:
        L = np.load(os.path.join(HERE, "_XL_all.npy"))
        _LP_IN_F = np.clip((L - XALL.mean(0)) / (XALL.std(0) + 1e-9), -6, 6).astype(np.float32)
    return _LP_IN_F


def embed(cfg, seed_mask, X=None, name=None):
    X = XS if X is None else X
    if cfg["emb"] == "pca":
        E = PCA(cfg["ncomp"], whiten=True, random_state=0).fit_transform(X)
    else:  # LDA fit on labelled training rows that are allowed (seed checked + all unchecked, given labels)
        fit = seed_mask | ((~CHK) & (YALL >= 0))
        Xf, yf = X[fit], YALL[fit]
        if cfg["aug"] > 0 and name == "F":   # band-limited augmentation: low-passed copies of the same labelled rows
            A = lp_in_f_scale(); rng = np.random.default_rng(0); idx = np.flatnonzero(fit)
            idx = idx[rng.random(len(idx)) < cfg["aug"]]          # aug = fraction of fit rows that get a copy
            Xf, yf = np.vstack([Xf, A[idx]]), np.concatenate([yf, YALL[idx]])
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=cfg["shrink"], n_components=40).fit(Xf, yf)
        E = lda.transform(X)
    return (E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def graph_for(cfg, seed):
    """view 'F', 'C' or 'FC' (concatenated features -> one LDA) or 'F+C' (two LDA graphs averaged)."""
    parts = cfg["view"].split("+")
    Gs = [knn_graph(embed(cfg, seed, view(v), name=v), cfg["k"], cfg["T"], cfg["mb"], cfg["snn"]) for v in parts]
    return sum(Gs) / len(Gs)


def knn_graph(E, k, T, mutual_boost, snn=0.0):
    n = len(E); rows, cols, vals = [], [], []
    for a in range(0, n, 800):
        S = E[a:a + 800] @ E.T; S[np.arange(len(S)), np.arange(a, a + len(S))] = -9
        nn = np.argpartition(-S, k, axis=1)[:, :k]; s = np.take_along_axis(S, nn, 1)
        rows.append(np.repeat(np.arange(a, a + len(S)), k)); cols.append(nn.ravel()); vals.append(np.exp((s.ravel() - 1) / T))
    W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    if snn > 0:   # shared-nearest-neighbour weighting: edges between clips with many common neighbours count more
        A = (W > 0).astype(np.float32); Sh = (A @ A.T).multiply(A) / k; W = (W + snn * W.multiply(Sh)).tocsr()
    M = W.minimum(W.T); W = (W + W.T) / 2 + mutual_boost * M      # reciprocal edges get extra weight
    d = np.asarray(W.sum(1)).ravel() + 1e-12; Dm = sp.diags(1 / np.sqrt(d))
    return Dm @ W @ Dm


def reliability(seed_mask):
    """Checked-only LogReg teacher -> rank of the given label for unchecked train clips."""
    m = LogisticRegression(C=0.05, max_iter=1000).fit(XS[seed_mask], YALL[seed_mask])
    u = np.flatnonzero((~CHK) & (YALL >= 0)); P = np.zeros((len(u), 41)); P[:, m.classes_] = m.predict_proba(XS[u])
    rank = (P > P[np.arange(len(u)), YALL[u]][:, None]).sum(1)
    return u, np.select([rank == 0, rank == 1, rank == 2], [1., .5, .25], .05)


def propagate(S, seed_mask, cfg):
    Y = np.zeros((S.shape[0], 41)); si = np.flatnonzero(seed_mask); Y[si, YALL[si]] = 1.0
    if cfg["lam"] > 0:
        u, r = reliability(seed_mask) if cfg["rel"] else (np.flatnonzero((~CHK) & (YALL >= 0)), None)
        Y[u, YALL[u]] += cfg["lam"] * (r if r is not None else 1.0)
    if cfg["mu"] > 0:   # seed every node with a supervised LogReg prior (F's LR part), then smooth it over the graph
        tr = seed_mask | ((~CHK) & (YALL >= 0)); w = np.where(CHK[tr], 1.0, 0.05)
        Xp = view(cfg["pview"])
        Xt, yt = Xp[tr], YALL[tr]
        if cfg["aug"] > 0 and cfg["pview"] == "F":   # same band-limited augmentation for the LogReg prior
            idx = np.flatnonzero(tr); keep = np.random.default_rng(1).random(len(idx)) < cfg["aug"]
            Xt, yt, w = np.vstack([Xt, lp_in_f_scale()[idx[keep]]]), np.concatenate([yt, YALL[idx[keep]]]), np.concatenate([w, w[keep]])
        m = LogisticRegression(C=0.05, max_iter=1500).fit(Xt, yt, sample_weight=w)
        P = np.zeros((S.shape[0], 41)); P[:, m.classes_] = m.predict_proba(Xp); Y = Y + cfg["mu"] * P
    F = Y.copy()
    for _ in range(cfg["iters"]): F = cfg["alpha"] * (S @ F) + (1 - cfg["alpha"]) * Y
    if cfg["gamma"] > 0: F = F / (F.sum(0, keepdims=True) + 1e-12) ** cfg["gamma"]   # class-mass calibration
    F = np.maximum(F, 1e-12); return F / F.sum(1, keepdims=True)


def run(mode, cfg):
    sb = kit.load_train(); ver = sb[sb.checked == 1].reset_index(drop=True)
    sb_pos = np.array([POS[i] for i in sb.id]); hold = pd.read_csv(os.path.join(ROOT, "referee", "holdout_labels.csv"))
    base_seed = np.zeros(len(IDS), bool); base_seed[sb_pos] = CHK[sb_pos]            # sandbox checked only
    unl_hold = np.zeros(len(IDS), bool); unl_hold[[POS[i] for i in hold.id]] = True
    cache = {}
    def graph(seed):
        key = "pca" if cfg["emb"] == "pca" else None
        if key and key in cache: return cache[key]
        G = graph_for(cfg, seed)
        if key: cache[key] = G
        return G
    if mode == "oof":
        oof = np.zeros((len(ver), 41)); t = time.time()
        for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(ver, ver.label)):
            seed = base_seed.copy(); qp = np.array([POS[i] for i in ver.id.values[te]]); seed[qp] = False
            seed &= ~unl_hold
            # unchecked holdout clips must not seed either: restrict unchecked seeding to the sandbox
            Fp = propagate_sandbox(graph(seed), seed, cfg, sb_pos); oof[te] = Fp[qp]
        m = gate.metrics(gate.per(oof)); np.save(os.path.join(kit.OOF_DIR, f"LP_{cfg['tag']}.npy"), oof)
        print(f"[LP {cfg['tag']}] OOF plain {m[0]:.4f} trainmix {m[1]:.4f} uniform {m[2]:.4f} ({time.time()-t:.0f}s)", flush=True)
        return m
    hp = np.array([POS[i] for i in hold.id]); Fp = propagate_sandbox(graph(base_seed), base_seed, cfg, sb_pos)
    s = kit.map3(hold.label.values, Fp[hp]); np.save(os.path.join(ROOT, "referee", "preds", f"LP_{cfg['tag']}.npy"), Fp[hp])
    print(f"[LP {cfg['tag']}] HOLDOUT MAP@3 {s:.4f}", flush=True); return s


def propagate_sandbox(S, seed, cfg, sb_pos):
    """Like propagate(), but unchecked seeding is limited to sandbox clips (holdout clips stay unlabeled)."""
    global YALL
    keep = YALL.copy(); mask = np.zeros(len(IDS), bool); mask[sb_pos] = True
    YALL = np.where(mask | CHK & seed, YALL, -1)
    try: return propagate(S, seed, cfg)
    finally: YALL = keep


DEF = dict(tag="base", emb="lda", ncomp=128, shrink=0.3, k=15, T=0.1, mb=1.0, alpha=0.9, iters=30, lam=0.0, rel=0, gamma=0.0, mu=0.0, view="F", pview="F", snn=0.0, aug=0.0)
if __name__ == "__main__":
    mode = sys.argv[1]; cfg = dict(DEF)
    for kv in sys.argv[2:]:
        k, v = kv.split("="); cfg[k] = v if isinstance(DEF[k], str) else type(DEF[k])(v)
    print(cfg, flush=True); run(mode, cfg)
