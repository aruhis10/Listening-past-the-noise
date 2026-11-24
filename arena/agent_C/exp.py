import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sandbox"))
import kit
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
df = kit.load_train()
F = kit.load_clip_features().set_index("id").loc[df.id]
X = F.values.astype(np.float64)
X[:, list(F.columns).index("duration")] = np.log(X[:, list(F.columns).index("duration")])
X = np.nan_to_num(X)
y = df.label.map(kit.CIDX).values; chk = df.checked.values
def lr(Xtr, ytr, w, C=0.05):
    m = LogisticRegression(C=C, max_iter=300); m.fit(Xtr, ytr, sample_weight=w); return m
def full(proba, cls):
    P = np.zeros((len(proba), 41)); P[:, cls] = proba; return P
def run(method, k=5, **kw):
    ver = np.where(chk == 1)[0]
    skf = StratifiedKFold(k, shuffle=True, random_state=0); sc = []
    for _, te in skf.split(ver, y[ver]):
        q = ver[te]; tr = np.setdiff1d(np.arange(len(y)), q)
        sc.append(kit.map3(df.label.values[q], method(tr, q, **kw)))
    return np.mean(sc)
def base(tr, q, w=0.3, C=0.05):
    s = StandardScaler().fit(X[tr]); Xt = s.transform(X[tr])
    m = lr(Xt, y[tr], np.where(chk[tr] == 1, 1.0, w), C)
    return full(m.predict_proba(s.transform(X[q])), m.classes_)
if __name__ == "__main__":
    t = time.time()
    for C in [0.02, 0.05, 0.2]:
        print("base C", C, run(base, C=C), time.time() - t, flush=True)

from sklearn.decomposition import PCA
def prep(tr, q, d=160):
    s = StandardScaler().fit(X[tr]); A = s.transform(X[tr]); B = s.transform(X[q])
    if d:
        p = PCA(d, whiten=False, random_state=0).fit(A); A = p.transform(A); B = p.transform(B)
    return A, B
def basep(tr, q, w=0.3, C=0.05, d=160):
    A, B = prep(tr, q, d)
    m = lr(A, y[tr], np.where(chk[tr] == 1, 1.0, w), C)
    return full(m.predict_proba(B), m.classes_)
def softfit(A, yv, ver, Q, w, C, topk=5):
    # rows: verified hard; unverified expanded with soft posterior Q (n_unv,41)
    rows=[A[ver]]; ys=[yv[ver]]; ws=[np.ones(ver.sum())]
    U = A[~ver]; Qu = Q[~ver]
    idx = np.argsort(-Qu, 1)[:, :topk]
    for k in range(topk):
        c = idx[:, k]; pw = Qu[np.arange(len(c)), c]; keep = pw > 0.02
        rows.append(U[keep]); ys.append(c[keep]); ws.append(w * pw[keep])
    m = lr(np.vstack(rows), np.concatenate(ys), np.concatenate(ws), C); return m
def em(tr, q, w=0.3, C=0.05, d=160, a=0.5, iters=1, kin=4, w2=None, prior_mode="oof"):
    A, B = prep(tr, q, d); yt = y[tr]; ver = chk[tr] == 1; n = len(tr)
    W = np.where(ver, 1.0, w)
    # OOF probs on train rows
    P = np.zeros((n, 41))
    Q = np.eye(41)[yt]
    for it in range(iters):
        skf = StratifiedKFold(kin, shuffle=True, random_state=it)
        for a_, b_ in skf.split(A, yt):
            if it == 0: m = lr(A[a_], yt[a_], W[a_], C)
            else:
                vm = ver.copy(); m = softfit(A[a_], yt[a_], ver[a_], Q[a_], w if w2 is None else w2, C)
            P[b_] = full(m.predict_proba(A[b_]), m.classes_)
        T = np.full((41,), (1 - a) / 40.0)
        L = P * T[None, :]; L[np.arange(n), yt] = P[np.arange(n), yt] * a
        Q = L / L.sum(1, keepdims=True); Q[ver] = np.eye(41)[yt[ver]]
    m = softfit(A, yt, ver, Q, w if w2 is None else w2, C)
    return full(m.predict_proba(B), m.classes_)

def ridge_fit(A, Y, w, lam):
    A1 = np.hstack([A, np.ones((len(A), 1))]); Aw = A1 * w[:, None]
    G = A1.T @ Aw + lam * np.eye(A1.shape[1]); G[-1, -1] -= lam
    return np.linalg.solve(G, Aw.T @ Y)
def ridge_pred(B, Wt, temp=10.0):
    S = np.hstack([B, np.ones((len(B), 1))]) @ Wt
    S = S * temp; S -= S.max(1, keepdims=True); E = np.exp(S); return E / E.sum(1, keepdims=True)
def prep0(tr, q):
    s = StandardScaler().fit(X[tr]); return s.transform(X[tr]), s.transform(X[q])
def ridge_base(tr, q, w=0.3, lam=100.0):
    A, B = prep0(tr, q); yt = y[tr]; W = np.where(chk[tr] == 1, 1.0, w)
    return ridge_pred(B, ridge_fit(A, np.eye(41)[yt], W, lam))
def ridge_em(tr, q, w=0.3, lam=100.0, a=0.5, iters=2, kin=5, temp=10.0, w2=None):
    A, B = prep0(tr, q); yt = y[tr]; ver = chk[tr] == 1; n = len(tr)
    W = np.where(ver, 1.0, w); Y0 = np.eye(41)[yt]; Q = Y0.copy()
    for it in range(iters):
        P = np.zeros((n, 41))
        for a_, b_ in StratifiedKFold(kin, shuffle=True, random_state=it).split(A, yt):
            P[b_] = ridge_pred(A[b_], ridge_fit(A[a_], Q[a_], W[a_] if it == 0 or w2 is None else np.where(ver[a_], 1.0, w2), lam), temp)
        L = P * ((1 - a) / 40.0); L[np.arange(n), yt] = P[np.arange(n), yt] * a
        Q = L / L.sum(1, keepdims=True); Q[ver] = Y0[ver]
    Wf = W if w2 is None else np.where(ver, 1.0, w2)
    return ridge_pred(B, ridge_fit(A, Q, Wf, lam))

def oof_ridge(A, Y, W, lam, kin=5, seed=0, strat=None):
    P = np.zeros(Y.shape)
    for a_, b_ in StratifiedKFold(kin, shuffle=True, random_state=seed).split(A, strat):
        P[b_] = ridge_pred(A[b_], ridge_fit(A[a_], Y[a_], W[a_], lam))
    return P
def ridge_filt(tr, q, w=0.05, lam=100.0, kk=3, wk=0.3, wd=0.0, wr=0.0, iters=1):
    A, B = prep0(tr, q); yt = y[tr]; ver = chk[tr] == 1; n = len(tr); Y0 = np.eye(41)[yt]
    W = np.where(ver, 1.0, w)
    for it in range(iters):
        P = oof_ridge(A, Y0, W, lam, seed=it, strat=yt)
        rank = (P > P[np.arange(n), yt][:, None]).sum(1)
        W = np.where(ver, 1.0, np.where(rank < kk, wk, wd))
    Y = Y0.copy()
    if wr > 0:
        R = (~ver) & (rank >= kk); am = P.argmax(1)
        A = np.vstack([A, A[R]]); Y = np.vstack([Y, np.eye(41)[am[R]]]); W = np.concatenate([W, np.full(R.sum(), wr)])
    return ridge_pred(B, ridge_fit(A, Y, W, lam))

def lrf(A, yv, wv, C):
    m = LogisticRegression(C=C, max_iter=200, tol=1e-3); m.fit(A, yv, sample_weight=wv); return m
def soft_rows(A, Y, W, topk=4, thr=0.03):
    idx = np.argsort(-Y, 1)[:, :topk]; R=[];ys=[];ws=[]
    for k in range(topk):
        c = idx[:, k]; pw = Y[np.arange(len(c)), c]; keep = pw > thr
        R.append(A[keep]); ys.append(c[keep]); ws.append(W[keep] * pw[keep])
    return np.vstack(R), np.concatenate(ys), np.concatenate(ws)
def lr_soft(tr, q, w=0.3, C=0.05, mode="boot", beta=0.6, a=0.5, w2=None, kin=4, cache={}):
    A, B = prep0(tr, q); yt = y[tr]; ver = chk[tr] == 1; n = len(tr); Y0 = np.eye(41)[yt]
    W = np.where(ver, 1.0, w)
    key = (tuple(q[:5]), w, C, kin)
    if key not in cache:
        P = np.zeros((n, 41))
        for a_, b_ in StratifiedKFold(kin, shuffle=True, random_state=0).split(A, yt):
            m = lrf(A[a_], yt[a_], W[a_], C); P[b_] = full(m.predict_proba(A[b_]), m.classes_)
        cache[key] = P
    P = cache[key]
    if mode == "boot": Q = beta * Y0 + (1 - beta) * P
    else:
        L = P * ((1 - a) / 40.0); L[np.arange(n), yt] = P[np.arange(n), yt] * a; Q = L / L.sum(1, keepdims=True)
    Q[ver] = Y0[ver]
    W2 = np.where(ver, 1.0, w if w2 is None else w2)
    Ar, yr, wr = soft_rows(A, Q, W2)
    m = lrf(Ar, yr, wr, C); return full(m.predict_proba(B), m.classes_)
def lr_base(tr, q, w=0.3, C=0.05, cw=False):
    A, B = prep0(tr, q); yt = y[tr]; W = np.where(chk[tr] == 1, 1.0, w)
    if cw:
        cnt = np.bincount(yt, weights=W, minlength=41); W = W * (cnt.mean() / cnt[yt]) ** cw
    m = lrf(A, yt, W, C); return full(m.predict_proba(B), m.classes_)
