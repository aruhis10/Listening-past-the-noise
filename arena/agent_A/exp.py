# fast experiment harness mirroring kit.cv_eval folds, using cached features
import sys, os, numpy as np, pandas as pd, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'sandbox'))
import kit
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

tr = kit.load_train()
cf = kit.load_clip_features().set_index('id').loc[tr.id]
ff = pd.read_pickle(os.path.join(os.path.dirname(__file__), '_ff.pkl')).set_index('id').loc[tr.id]
y = tr.label.map(kit.CIDX).values; chk = tr.checked.values
def get_X(kind):
    if kind == 'clip': return cf.values.astype(np.float32)
    if kind == 'frame': return ff.values.astype(np.float32)
    return np.hstack([cf.values, ff.values]).astype(np.float32)

def folds(k=5, seed=0):
    ver = np.where(chk == 1)[0]
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    for _, te in skf.split(ver, y[ver]):
        q = ver[te]; m = np.ones(len(y), bool); m[q] = False
        yield np.where(m)[0], q

def weights(idx, wu, cb):
    w = np.where(chk[idx] == 1, 1.0, wu)
    if cb:
        cnt = np.bincount(y[idx], weights=w, minlength=41)
        w = w * (cnt.mean() / cnt[y[idx]]) ** cb
    return w

def run(model, X, k=5, **kw):
    sc = []; P = np.zeros((len(y), 41))
    for tri, te in folds(k):
        p = model(X[tri], y[tri], weights(tri, kw.get('wu', .3), kw.get('cb', 0)), X[te], kw)
        P[te] = p
        sc.append(kit.map3(np.array(kit.CLASSES)[y[te]], p))
    return np.mean(sc), P

def lr(Xtr, ytr, w, Xte, kw):
    s = StandardScaler().fit(Xtr); 
    m = LogisticRegression(C=kw.get('C', .05), max_iter=2000).fit(np.nan_to_num(s.transform(Xtr)), ytr, sample_weight=w)
    return m.predict_proba(np.nan_to_num(s.transform(Xte)))

def gbm(Xtr, ytr, w, Xte, kw):
    m = lgb.LGBMClassifier(n_estimators=kw.get('n', 400), learning_rate=kw.get('lr', .05), num_leaves=kw.get('nl', 15),
        min_child_samples=kw.get('mcs', 10), subsample=.8, subsample_freq=1, colsample_bytree=kw.get('cs', .3),
        reg_lambda=kw.get('l2', 1.0), max_bin=kw.get('mb', 63), n_jobs=2, random_state=0, verbose=-1)
    m.fit(Xtr, ytr, sample_weight=w)
    return m.predict_proba(Xte)
