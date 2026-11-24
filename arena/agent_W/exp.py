import os, sys, time, json
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
H = os.path.dirname(os.path.abspath(__file__))
SB = os.path.join(H, '..', 'sandbox'); sys.path.insert(0, SB)
import kit
df = kit.load_train()
y_all = np.array([kit.CIDX[l] for l in df.label]); v_all = df.checked.values == 1
ver_idx = np.where(v_all)[0]
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=0).split(ver_idx, df.label.values[ver_idx]))


def dclip():
    p = os.path.join(H, 'cache', 'dclip.npy')
    if not os.path.exists(p):
        sys.path.insert(0, os.path.join(H, '..', 'agent_D'))
        import solution as D
        np.save(p, D._features(list(df.id), kit.FEAT_DIR))
    return np.load(p)


def knn_proba(Ztr, ytr, wtr, Zte, k=100, temp=0.1):
    S = Zte @ Ztr.T
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    P = np.zeros((len(Zte), 41))
    for i in range(len(Zte)):
        j = nn[i]; np.add.at(P[i], ytr[j], wtr[j] * np.exp(S[i, j] / temp))
    return P / P.sum(1, keepdims=True)


def agg(P, G, n, mode):
    out = np.zeros((n, 41))
    if mode == 'log':
        L = np.log(np.clip(P, 1e-6, 1))
        np.add.at(out, G, L); cnt = np.bincount(G, minlength=n)[:, None]
        out = out / cnt; out = np.exp(out - out.max(1, keepdims=True))
    else:
        np.add.at(out, G, P)
    return out / out.sum(1, keepdims=True)


def run(cfg, nfold=5):
    d = np.load(os.path.join(H, 'cache', f"win{cfg.get('win', 64)}.npz"))
    X, L, G = d['X'].astype(np.float64), d['L'], d['G']
    if cfg.get('cols') is not None:
        X = X[:, cfg['cols']]
    if cfg.get('clipctx'):
        Dc = dclip(); Dc = (Dc - Dc.mean(0)) / (Dc.std(0) + 1e-9)
        X = np.hstack([X, Dc[G] * cfg.get('cscale', 1.0)])
    res = {}
    oofs = {}
    for f, (_, te) in enumerate(FOLDS[:nfold]):
        te_clips = ver_idx[te]
        is_te = np.zeros(len(df), bool); is_te[te_clips] = True
        trw = ~is_te[G]
        if cfg.get('drop_db') is not None:
            trw &= L > -cfg['drop_db']
        Xtr = X[trw]; Gtr = G[trw]; ytr = y_all[Gtr]; vtr = v_all[Gtr]
        nwin = np.bincount(Gtr, minlength=len(df))[Gtr]
        sc = StandardScaler().fit(Xtr)
        A = np.clip(sc.transform(Xtr), -6, 6)
        # test windows
        tew = is_te[G]; Gte = G[tew]
        remap = -np.ones(len(df), int); remap[te_clips] = np.arange(len(te_clips))
        Gte2 = remap[Gte]
        B = np.clip(sc.transform(X[tew]), -6, 6)
        Ps = {}
        if cfg.get('lr', True):
            w = np.where(vtr, 1.0, cfg.get('wlr', 0.05))
            if cfg.get('perclip'): w = w / nwin * nwin.mean()
            lr = LogisticRegression(C=cfg.get('C', 0.05), max_iter=cfg.get('it', 300), tol=1e-3).fit(A, ytr, sample_weight=w)
            if cfg.get('mil'):
                pl = lr.predict_proba(A)[np.arange(len(A)), np.searchsorted(lr.classes_, ytr)]
                cs = np.bincount(Gtr, pl, minlength=len(df)); cn = np.bincount(Gtr, minlength=len(df))
                rel = pl / (cs[Gtr] / cn[Gtr] + 1e-9)
                w2 = w * np.clip(rel, 0.1, 3) ** cfg['mil']
                lr = LogisticRegression(C=cfg.get('C', 0.05), max_iter=cfg.get('it', 300), tol=1e-3, warm_start=True).fit(A, ytr, sample_weight=w2)
            Pw = np.zeros((len(B), 41)); Pw[:, lr.classes_] = lr.predict_proba(B)
            for m in ('log', 'mean'): Ps['lr_' + m] = agg(Pw, Gte2, len(te_clips), m)
        if cfg.get('knn', True):
            lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=cfg.get('shr', 0.3), n_components=40).fit(A, ytr)
            Z = lda.transform(A); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
            Zb = lda.transform(B); Zb /= np.linalg.norm(Zb, axis=1, keepdims=True) + 1e-12
            wk = np.where(vtr, 1.0, cfg.get('wknn', 0.03))
            if cfg.get('perclip'): wk = wk / nwin * nwin.mean()
            Pw = knn_proba(Z, ytr, wk, Zb, cfg.get('k', 100), cfg.get('temp', 0.1))
            for m in ('log', 'mean'): Ps['knn_' + m] = agg(Pw, Gte2, len(te_clips), m)
        for kk, P in Ps.items():
            oofs.setdefault(kk, np.zeros((len(ver_idx), 41)))[te] = P
        print(f'fold {f}', {k: round(kit.map3(df.label.values[te_clips], P), 4) for k, P in Ps.items()}, flush=True)
    return oofs


def report(oofs, nfold=5, extra=None):
    te = np.concatenate([FOLDS[f][1] for f in range(nfold)])
    lab = df.label.values[ver_idx[te]]
    out = {}
    for k, P in oofs.items():
        out[k] = tuple(round(x, 4) for x in kit.scores(lab, P[te]))
    print(json.dumps(out), flush=True)
    return out


if __name__ == '__main__':
    cfg = json.loads(sys.argv[1]); name = sys.argv[2]
    t = time.time()
    oofs = run(cfg)
    os.makedirs(os.path.join(H, 'oofx'), exist_ok=True)
    for k, P in oofs.items(): np.save(os.path.join(H, 'oofx', f'{name}_{k}.npy'), P)
    print(name, cfg, round(time.time() - t))
    report(oofs)
