import os, sys, time, json
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'sandbox'))
import kit

B = joblib.load(os.path.join(HERE, '_blocks.pkl'))
df = kit.load_train()
Y = np.array([kit.CIDX[l] for l in df.label]); V = df.checked.values == 1
ver_idx = np.where(V)[0]
ver = df[V].reset_index(drop=True)
skf = list(StratifiedKFold(5, shuffle=True, random_state=0).split(ver, ver.label))


def build(names, bscale=True):
    Xs = []
    for n in names:
        X = B[n]
        Xs.append((X, n))
    return Xs


def prep(names, tr, te, bscale):
    A, Bt = [], []
    for n in names:
        X = B[n]
        sc = StandardScaler().fit(X[tr])
        a = np.clip(sc.transform(X[tr]), -6, 6); b = np.clip(sc.transform(X[te]), -6, 6)
        if bscale:  # per-block scaling: block contributes as if it had sqrt(dim_ref) dims
            f = np.sqrt(323.0 / X.shape[1]) if bscale == 'sqrt' else 1.0
            f = min(f, 1.5)
            a *= f; b *= f
        A.append(a); Bt.append(b)
    return np.hstack(A), np.hstack(Bt)


def knn(Z, y, w, Zb, k, temp):
    S = Zb @ Z.T
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    P = np.zeros((len(Zb), 41))
    for i in range(len(Zb)):
        j = nn[i]
        np.add.at(P[i], y[j], w[j] * np.exp(S[i, j] / temp))
    return P / P.sum(1, keepdims=True)


def fold_run(fi, cfg):
    _, te_v = skf[fi]
    te = ver_idx[te_v]
    tr = np.setdiff1d(np.arange(len(df)), te)
    A, Bt = prep(cfg['blocks'], tr, te, cfg.get('bscale', False))
    y = Y[tr]; v = V[tr]
    w = np.where(v, 1.0, cfg.get('w_lr', 0.05))
    if cfg.get('agree'):
        w = agreement_weights(A, y, v, cfg)
    out = {}
    if cfg.get('lr', True):
        lr = LogisticRegression(C=cfg.get('C', 0.05), max_iter=2000).fit(A, y, sample_weight=w)
        P = np.zeros((len(Bt), 41)); P[:, lr.classes_] = lr.predict_proba(Bt); out['lr'] = P
    if cfg.get('knn', True):
        lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=cfg.get('shrink', 0.3), n_components=cfg.get('ncomp', 40)).fit(A, y)
        Z = lda.transform(A); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
        Zb = lda.transform(Bt); Zb /= np.linalg.norm(Zb, axis=1, keepdims=True) + 1e-12
        wk = np.where(v, 1.0, cfg.get('w_knn', 0.03))
        if cfg.get('agree') and cfg.get('agree_knn'):
            wk = np.where(v, 1.0, w * cfg.get('w_knn', 0.03) / cfg.get('w_lr', 0.05))
        out['knn'] = {kk: {t: knn(Z, y, wk, Zb, kk, t) for t in cfg.get('temps', [0.1])} for kk in cfg.get('ks', [100])}
    return te_v, out


def agreement_weights(A, y, v, cfg):
    # stage 1: K-fold OOF on training rows (LR with base weights)
    K = cfg.get('agree_k', 4)
    base = np.where(v, 1.0, cfg.get('w_lr', 0.05))
    oof = np.zeros((len(y), 41))
    for tr2, te2 in StratifiedKFold(K, shuffle=True, random_state=1).split(A, y):
        m = LogisticRegression(C=cfg.get('C', 0.05), max_iter=500).fit(A[tr2], y[tr2], sample_weight=base[tr2])
        oof[np.ix_(te2, m.classes_)] = m.predict_proba(A[te2])
    rank = (oof > oof[np.arange(len(y)), y][:, None]).sum(1)  # 0 = top1
    p = oof[np.arange(len(y)), y]
    agree = (rank < cfg.get('agree_top', 1)) & (p > cfg.get('agree_t', 0.2))
    w = np.where(v, 1.0, np.where(agree, cfg.get('w_hi', 0.3), cfg.get('w_lo', 0.02)))
    return w


def run(cfg, tag=''):
    t = time.time()
    res = joblib.Parallel(n_jobs=2)(joblib.delayed(fold_run)(f, cfg) for f in range(5))
    oof = {}
    for te_v, out in res:
        for key, val in out.items():
            if key == 'lr':
                oof.setdefault('lr', np.zeros((len(ver), 41)))[te_v] = val
            else:
                for kk, d in val.items():
                    for tt, P in d.items():
                        oof.setdefault(f'knn{kk}_{tt}', np.zeros((len(ver), 41)))[te_v] = P
    lines = []
    for key, P in oof.items():
        lines.append(f'{key}: {kit.scores(ver.label, P)}')
    if 'lr' in oof:
        for key in [k for k in oof if k.startswith('knn')]:
            lines.append(f'lr+{key}: {kit.scores(ver.label, 0.5*oof["lr"]+0.5*oof[key])}')
    msg = f'== {tag} {json.dumps({k: v for k, v in cfg.items()})} ({time.time()-t:.0f}s)\n' + '\n'.join(lines)
    print(msg, flush=True)
    with open(os.path.join(HERE, 'exp.log'), 'a') as f: f.write(msg + '\n')
    return oof


if __name__ == '__main__':
    exec(open(sys.argv[1]).read())
