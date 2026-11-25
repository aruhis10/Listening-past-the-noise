"""Experiments: per-class noisy-row weights estimated from verified data. Same 5 folds as kit.oof_eval.
Caches per-component OOF probs in _oof/<tag>.npy (row order = arena/oof/ids.csv)."""
import os, sys, time, json
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'arena/sandbox'))
import kit
OUT = os.path.join(HERE, '_oof'); os.makedirs(OUT, exist_ok=True)
NAMES = ['CLIP', 'D', 'MOD', 'MF40', 'TEMP', 'HP']
Z = np.load(os.path.join(HERE, '_X.npz'))
df = kit.load_train()
RAW = np.hstack([Z[n] for n in NAMES]); BL = [Z[n].shape[1] for n in NAMES]
Y = np.array([kit.CIDX[l] for l in df.label]); V = df.checked.values == 1
LOGD = Z['CLIP'][:, 0]
ver_idx = np.where(V)[0]
ver = df[V].reset_index(drop=True)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=0).split(ver, ver.label))


def scale(tr):
    out = []; o = 0
    for d in BL:
        sc = StandardScaler().fit(RAW[tr, o:o + d]); out.append((o, d, sc)); o += d
    return lambda idx: np.hstack([np.clip(sc.transform(RAW[idx, o:o + d]), -6, 6) for o, d, sc in out])


def rel_stats(A, tr, k_inner=5):
    """Per-class reliability from VERIFIED train rows only. Returns dict of per-class arrays."""
    trv = tr[V[tr]]; tru = tr[~V[tr]]
    m = LogisticRegression(C=0.05, max_iter=2000).fit(A[trv], Y[trv])
    P = np.zeros((len(tru), 41)); P[:, m.classes_] = m.predict_proba(A[tru])
    p_lab = P[np.arange(len(tru)), Y[tru]]
    rank = (P > p_lab[:, None]).sum(1)
    # clean-recall estimate of the verified-only model via inner CV on verified train rows
    Pv = np.zeros((len(trv), 41))
    for a, b in StratifiedKFold(k_inner, shuffle=True, random_state=1).split(trv, Y[trv]):
        mm = LogisticRegression(C=0.05, max_iter=2000).fit(A[trv[a]], Y[trv[a]])
        Pv[np.ix_(b, mm.classes_)] = mm.predict_proba(A[trv[b]])
    pv_lab = Pv[np.arange(len(trv)), Y[trv]]; rv = (Pv > pv_lab[:, None]).sum(1)
    st = {}
    for name, hit, hv in [('top1', rank < 1, rv < 1), ('top3', rank < 3, rv < 3), ('soft', p_lab, pv_lab)]:
        n = np.bincount(Y[tru], minlength=41); h = np.bincount(Y[tru], hit.astype(float), 41)
        nv = np.bincount(Y[trv], minlength=41); hvv = np.bincount(Y[trv], hv.astype(float), 41)
        g = h.sum() / n.sum(); gv = hvv.sum() / nv.sum()
        r = (h + 10 * g) / (n + 10)               # Beta-smoothed noisy hit rate
        rc = (hvv + 7 * gv) / (nv + 7)            # strongly shrunk clean recall
        st[name] = r; st[name + '_cal'] = np.clip(r / rc * gv, 0, 1)  # recall-corrected
    # duration stats of verified rows per class (pooled std shrinkage)
    mu = np.array([LOGD[trv][Y[trv] == c].mean() for c in range(41)])
    sd_c = np.array([LOGD[trv][Y[trv] == c].std() for c in range(41)])
    nv = np.bincount(Y[trv], minlength=41); sd_pool = np.sqrt(np.mean(sd_c ** 2))
    sd = np.sqrt((nv * sd_c ** 2 + 5 * sd_pool ** 2) / (nv + 5))
    st['dur_mu'] = mu; st['dur_sd'] = sd
    return st


def class_w(st, key, w0, gam, lo, hi):
    if gam == 0: return np.full(41, w0)
    r = st[key]; return np.clip(w0 * (r / r.mean()) ** gam, lo, hi)


def row_w(st, tr, wc, dur_beta=0.0, floor=0.0):
    w = wc[Y[tr]].copy()
    if dur_beta > 0:
        z = (LOGD[tr] - st['dur_mu'][Y[tr]]) / st['dur_sd'][Y[tr]]
        k = np.maximum(np.exp(-dur_beta * z ** 2 / 2), floor)
        w = w * k / k[~V[tr]].mean()  # keep mean noisy weight
    return np.where(V[tr], 1.0, w)


def knn(Zq, Zt, yt, wt, K=100, T=0.1):
    S = Zq @ Zt.T; nn = np.argpartition(-S, K, axis=1)[:, :K]
    P = np.zeros((len(Zq), 41))
    for i in range(len(Zq)):
        j = nn[i]; np.add.at(P[i], yt[j], wt[j] * np.exp(S[i, j] / T))
    return P / P.sum(1, keepdims=True)


def run(lr_cfgs, knn_cfgs):
    """lr_cfgs/knn_cfgs: dict tag -> (key, w0, gam, lo, hi, dur_beta, floor). Skips cached tags."""
    lr_todo = {t: c for t, c in lr_cfgs.items() if not os.path.exists(os.path.join(OUT, 'lr_' + t + '.npy'))}
    kn_todo = {t: c for t, c in knn_cfgs.items() if not os.path.exists(os.path.join(OUT, 'kn_' + t + '.npy'))}
    if not lr_todo and not kn_todo: return
    res = {('lr', t): np.zeros((len(ver), 41)) for t in lr_todo}
    res.update({('kn', t): np.zeros((len(ver), 41)) for t in kn_todo})
    allst = []
    for f, (_, te) in enumerate(FOLDS):
        t0 = time.time()
        q = ver_idx[te]; tr = np.setdiff1d(np.arange(len(df)), q)
        tf = scale(tr); A = tf(tr); Aq = tf(q)
        st = rel_stats(_Afull(A, tr), tr)
        allst.append({k: v.tolist() for k, v in st.items()})
        for t, c in lr_todo.items():
            w = row_w(st, tr, class_w(st, *c[:5]), *c[5:])
            m = LogisticRegression(C=0.05, max_iter=2000).fit(A, Y[tr], sample_weight=w)
            P = np.zeros((len(q), 41)); P[:, m.classes_] = m.predict_proba(Aq); res[('lr', t)][te] = P
        if kn_todo:
            lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=0.3, n_components=40).fit(A, Y[tr])
            Zt = lda.transform(A); Zt /= np.linalg.norm(Zt, axis=1, keepdims=True) + 1e-12
            Zq = lda.transform(Aq); Zq /= np.linalg.norm(Zq, axis=1, keepdims=True) + 1e-12
            for t, c in kn_todo.items():
                w = row_w(st, tr, class_w(st, *c[:5]), *c[5:])
                res[('kn', t)][te] = knn(Zq, Zt, Y[tr], w)
        print(f'fold {f} done {time.time() - t0:.0f}s', flush=True)
    for (kind, t), P in res.items(): np.save(os.path.join(OUT, f'{kind}_{t}.npy'), P)
    json.dump(allst, open(os.path.join(OUT, 'relstats.json'), 'w'))


class _Afull:  # helper so rel_stats can index train-local matrix by global ids
    def __init__(s, A, tr): s.A = A; s.pos = {g: i for i, g in enumerate(tr)}
    def __getitem__(s, idx): return s.A[[s.pos[g] for g in idx]]


if __name__ == '__main__':
    import importlib
    cfg = importlib.import_module(sys.argv[1]) if len(sys.argv) > 1 else None
    run(cfg.LR, cfg.KN)
