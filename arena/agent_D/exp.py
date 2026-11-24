import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sandbox'))
import kit
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA

df = kit.load_train()
F = kit.load_clip_features(ids=df.id)
X0 = F.drop(columns='id').values.astype(np.float64)
cols = F.columns[1:]
X0[:, list(cols).index('duration')] = np.log(X0[:, list(cols).index('duration')])
if os.environ.get('FF'):
    X0 = np.hstack([X0, np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ff_cache.npy'))])
y = np.array([kit.CIDX[l] for l in df.label]); chk = df.checked.values

def splits(k=3):
    ver = np.where(chk == 1)[0]
    skf = StratifiedKFold(k, shuffle=True, random_state=0)
    for _, te in skf.split(ver, y[ver]):
        q = ver[te]; tr = np.setdiff1d(np.arange(len(y)), q); yield tr, q

def m3(yq, P):
    t3 = np.argsort(-P, 1)[:, :3]; return np.mean(sum((t3[:, k] == yq) / (k + 1) for k in range(3)))

def run(name, fn, k=3):
    t = time.time(); s = []; Ps=[]
    for tr, q in splits(k):
        P = fn(tr, q); s.append(m3(y[q], P))
    print(f"{name}: {np.mean(s):.4f} ({time.time()-t:.0f}s)", flush=True); return np.mean(s)

def prep(tr, q, kind='std'):
    if kind == 'qt':
        sc = QuantileTransformer(output_distribution='normal', n_quantiles=500, random_state=0).fit(X0[tr])
    else: sc = StandardScaler().fit(X0[tr])
    return np.clip(sc.transform(X0[tr]), -6, 6), np.clip(sc.transform(X0[q]), -6, 6)

def full(P, classes):
    out = np.zeros((P.shape[0], 41)); out[:, classes] = P; return out

def lr(w=0.3, C=0.05, kind='std'):
    def f(tr, q):
        A, B = prep(tr, q, kind); sw = np.where(chk[tr] == 1, 1.0, w)
        m = LogisticRegression(C=C, max_iter=2000).fit(A, y[tr], sample_weight=sw)
        return full(m.predict_proba(B), m.classes_)
    return f

def svm(w=0.3, C=1.0, kind='std', g='scale'):
    def f(tr, q):
        A, B = prep(tr, q, kind); sw = np.where(chk[tr] == 1, 1.0, w)
        m = SVC(C=C, gamma=g, probability=True, random_state=0).fit(A, y[tr], sample_weight=sw)
        return full(m.predict_proba(B), m.classes_)
    return f

if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'lr':
        for kind in ['std', 'qt']:
            for C in [0.01, 0.05]:
                for w in [0.2, 0.4]:
                    run(f'lr {kind} C{C} w{w}', lr(w, C, kind))
    if which == 'svm':
        for kind in ['std', 'qt']:
            for C in [1, 4]:
                for w in [0.3]:
                    run(f'svm {kind} C{C} w{w}', svm(w, C, kind))

def lda_knn(w=0.3, nc=40, k=15, shrink=0.5, fit_on='all', mode='knn'):
    def f(tr, q):
        A, B = prep(tr, q, 'std')
        if fit_on == 'ver':
            idx = chk[tr] == 1
        elif fit_on == 'dup':
            idx = np.concatenate([np.arange(len(tr))] + [np.where(chk[tr] == 1)[0]] * 4)
        else: idx = np.ones(len(tr), bool)
        lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=shrink, n_components=nc).fit(A[idx], y[tr][idx])
        Za, Zb = lda.transform(A), lda.transform(B)
        if mode == 'lda': return full(lda.predict_proba(B), lda.classes_)
        Za /= np.linalg.norm(Za, axis=1, keepdims=True); Zb /= np.linalg.norm(Zb, axis=1, keepdims=True)
        S = Zb @ Za.T; sw = np.where(chk[tr] == 1, 1.0, w)
        nn = np.argsort(-S, 1)[:, :k]
        P = np.zeros((len(q), 41))
        for i in range(len(q)):
            for j in nn[i]: P[i, y[tr][j]] += sw[j] * np.exp(S[i, j] / 0.1)
        return P / P.sum(1, keepdims=True)
    return f

if __name__ == '__main__' and sys.argv[1] == 'lda':
    for fo in ['all', 'ver']:
        for sh in [0.3, 0.7]:
            run(f'lda-proba {fo} sh{sh}', lda_knn(fit_on=fo, shrink=sh, mode='lda'))
            for k in [10, 30]:
                run(f'lda-knn {fo} sh{sh} k{k}', lda_knn(fit_on=fo, shrink=sh, k=k))

def frame_feats(ids, feat_dir=kit.FEAT_DIR):
    out = []
    for i in ids:
        Fm = kit.load_frames(i, feat_dir)
        M = Fm[:, :128]; M = M - M.max()  # loudness-normalised log-mel
        M = M.reshape(len(M), 64, 2).mean(2)
        E = M.mean(1)
        act = E >= np.percentile(E, 50) if len(E) > 3 else np.ones(len(E), bool)
        Ma = M[act]
        dM = np.abs(np.diff(M, axis=0)).mean(0) if len(M) > 1 else np.zeros(64)
        out.append(np.concatenate([M.mean(0), M.std(0), Ma.mean(0), np.percentile(M, 95, 0), dM,
                                   [E.std(), np.mean(E > E.max() - 20), np.log(len(M))]]))
    return np.array(out)

if __name__ == '__main__' and sys.argv[1] == 'ff':
    t = time.time(); FF = frame_feats(df.id); print(FF.shape, time.time() - t)
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ff_cache.npy'), FF)

def lda_svm(w=0.3, C=1.0, shrink=0.3, g='scale'):
    def f(tr, q):
        A, B = prep(tr, q, 'std'); sw = np.where(chk[tr] == 1, 1.0, w)
        lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=shrink, n_components=40).fit(A, y[tr])
        Za, Zb = lda.transform(A), lda.transform(B)
        m = SVC(C=C, gamma=g, probability=True, random_state=0).fit(Za, y[tr], sample_weight=sw)
        return full(m.predict_proba(Zb), m.classes_)
    return f

if __name__ == '__main__' and sys.argv[1] == 'ldasvm':
    for C in [0.3, 1, 3]:
        run(f'lda-svm C{C}', lda_svm(C=C))

def cache_run(name, fn, k=3):
    tag = ('ff_' if os.environ.get('FF') else '') + name
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache', f'{tag}_k{k}.npy')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p): return np.load(p)
    Ps = [];
    for tr, q in splits(k): Ps.append(fn(tr, q))
    P = np.vstack(Ps); np.save(p, P); return P

if __name__ == '__main__' and sys.argv[1] == 'cache':
    M = {'lr': lr(0.1, 0.05), 'lr05': lr(0.05, 0.05), 'lr02': lr(0.02, 0.05), 'lr05c1': lr(0.05, 0.1), 'ldaknn': lda_knn(shrink=0.3, k=30), 'ldaknn1': lda_knn(w=0.1, shrink=0.3, k=30), 'ldasvm': lda_svm(C=1), 'ldasvm1': lda_svm(w=0.1, C=1), 'ldalda': lda_knn(shrink=0.3, mode='lda'), 'knn03': lda_knn(w=0.03, shrink=0.3, k=30), 'knn03k50': lda_knn(w=0.03, shrink=0.3, k=60), 'ldasvm3': lda_svm(w=0.3, C=1), 'knn01k100': lda_knn(w=0.01, shrink=0.3, k=100), 'knn03k100': lda_knn(w=0.03, shrink=0.3, k=100), 'knndup': lda_knn(w=0.03, shrink=0.3, k=60, fit_on='dup'), 'ldasvm03': lda_svm(w=0.03, C=1)}
    for n in sys.argv[2:]:
        t = time.time(); P = cache_run(n, M[n])
        yq = np.concatenate([y[q] for _, q in splits(3)]); print(n, m3(yq, P), time.time() - t, flush=True)

def clean_lr(w=0.2, C=0.05, alpha=1.0):
    def f(tr, q):
        A, B = prep(tr, q, 'std'); ytr = y[tr]; v = chk[tr] == 1
        sw = np.where(v, 1.0, w)
        oof = np.zeros((len(tr), 41))
        for a, b in StratifiedKFold(4, shuffle=True, random_state=1).split(A, ytr):
            m = LogisticRegression(C=C, max_iter=1000).fit(A[a], ytr[a], sample_weight=sw[a])
            oof[b] = full(m.predict_proba(A[b]), m.classes_)
        pg = oof[np.arange(len(tr)), ytr]
        sw2 = np.where(v, 1.0, w * np.clip(pg * 41 / 4, 0, 1) ** alpha)
        m = LogisticRegression(C=C, max_iter=2000).fit(A, ytr, sample_weight=sw2)
        return full(m.predict_proba(B), m.classes_)
    return f

if __name__ == '__main__' and sys.argv[1] == 'lr2':
    for w in [0.1, 0.2]:
        run(f'lr C0.05 w{w}', lr(w, 0.05))
if __name__ == '__main__' and sys.argv[1] == 'clean':
    for w,a in [(0.4,1.0)]:
        run(f'clean w{w} a{a}', clean_lr(w, 0.05, a))
