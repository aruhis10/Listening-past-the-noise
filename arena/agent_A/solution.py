"""Agent A: rich handcrafted features + LightGBM / LogReg blend with noisy-label weighting."""
import os, sys, time, hashlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'sandbox'))
import kit
from feats import frame_features
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

CFG = dict(wu=0.3, C=0.05, gb_cb=0.5, n=150, lr=0.1, nl=7, mcs=10, cs=0.2, l2=1.0, blend=0.3,
           fit_budget=200.0)  # seconds: GBM stops adding trees once fit() has used this much time
CACHE = os.path.join(HERE, '_cache')
_mem = {}
_state = {}


def _features(ids, feat_dir):
    feat_dir = os.path.abspath(feat_dir)
    key = hashlib.md5(feat_dir.encode()).hexdigest()[:12]
    if key not in _mem:
        p = os.path.join(CACHE, key + '.pkl')
        _mem[key] = pd.read_pickle(p) if os.path.exists(p) else None
    df = _mem[key]
    ids = list(ids)
    have = set() if df is None else set(df.index)
    miss = [i for i in ids if i not in have]
    if miss:
        cf = kit.load_clip_features(feat_dir).set_index('id').loc[miss]
        ff = frame_features(miss, feat_dir).set_index('id')
        new = pd.concat([cf, ff], axis=1)
        df = new if df is None else pd.concat([df, new])
        _mem[key] = df
        try:
            os.makedirs(CACHE, exist_ok=True); df.to_pickle(os.path.join(CACHE, key + '.pkl'))
        except Exception:
            pass
    cols = _state.setdefault('cols', list(df.columns))  # REFEREE FIX: pin column order learned at fit
    return df.loc[ids, cols].values.astype(np.float32)


def _weights(y, chk, wu, cb):
    w = np.where(chk == 1, 1.0, wu)
    if cb:
        cnt = np.bincount(y, weights=w, minlength=41)
        w = w * (cnt.mean() / np.maximum(cnt[y], 1e-6)) ** cb
    return w


def fit(train_df, audio_dir, feat_dir):
    c = CFG
    t0 = time.time()
    _state.pop('cols', None)
    X = _features(train_df.id, feat_dir)
    y = train_df.label.map(kit.CIDX).values
    chk = train_df.checked.values
    sc = StandardScaler().fit(X)
    Xs = np.nan_to_num(sc.transform(X))
    lr = LogisticRegression(C=c['C'], max_iter=2000).fit(Xs, y, sample_weight=_weights(y, chk, c['wu'], 0))
    gb = None
    if time.time() - t0 < c['fit_budget'] - 20:
        def guard(env):
            if time.time() - t0 > c['fit_budget']:
                raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)
        gb = lgb.LGBMClassifier(n_estimators=c['n'], learning_rate=c['lr'], num_leaves=c['nl'], min_child_samples=c['mcs'],
                                subsample=.8, subsample_freq=1, colsample_bytree=c['cs'], reg_lambda=c['l2'], max_bin=63,
                                n_jobs=2, random_state=0, verbose=-1)
        gb.fit(X, y, sample_weight=_weights(y, chk, c['wu'], c['gb_cb']), callbacks=[guard])
    _state.update(sc=sc, lr=lr, gb=gb)


def predict_proba(ids, audio_dir, feat_dir):
    X = _features(ids, feat_dir)
    s = _state
    p1 = s['lr'].predict_proba(np.nan_to_num(s['sc'].transform(X)))
    b = CFG['blend'] if s['gb'] is not None else 0.0
    p2 = s['gb'].predict_proba(X) if s['gb'] is not None else 0.0
    P = np.zeros((len(X), 41))
    P[:, s['lr'].classes_] += (1 - b) * p1
    if b > 0:
        P[:, s['gb'].classes_] += b * p2
    return P
