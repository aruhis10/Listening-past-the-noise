"""Fast experiment harness: encode once (codebooks fit on all train frames, unsupervised),
then sweep classifiers with the kit's verified-holdout CV split."""
import os, sys, time, pickle
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SB = os.path.join(HERE, "..", "sandbox")
sys.path.insert(0, SB); sys.path.insert(0, HERE)
import kit, solution as S
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

df = kit.load_train()
cache = os.path.join(HERE, "_enc.pkl")
if os.path.exists(cache):
    XB, XF, XC = pickle.load(open(cache, "rb"))
else:
    S.CFG["USE_CLIP"] = False
    ids = list(df.id)
    frames = S._load_many(ids, kit.FEAT_DIR)
    S.CFG.update(USE_BOW=True, USE_FV=False)
    # fit codebooks via fit() internals with a dummy classifier skip: replicate
    import types
    rng = np.random.RandomState(0)
    S.fit.__globals__["LogisticRegression"] = lambda **k: types.SimpleNamespace(fit=lambda *a, **kk: None)
    S.CFG.update(USE_BOW=True, USE_FV=True)
    t = time.time(); S.fit(df, kit.AUDIO_DIR, kit.FEAT_DIR); print("fit", time.time() - t)
    S.CFG.update(USE_BOW=True, USE_FV=False); XB = S._encode(frames)
    S.CFG.update(USE_BOW=False, USE_FV=True); XF = S._encode(frames)
    XC = S._clip_feats(ids, kit.FEAT_DIR)
    pickle.dump((XB, XF, XC), open(cache, "wb"))

from sklearn.preprocessing import StandardScaler
XCs = StandardScaler().fit_transform(XC)
y = np.array([kit.CIDX[l] for l in df.label]); chk = df.checked.values == 1


def cv(X, wun=0.3, C=0.5, k=5, model=None):
    ver = np.where(chk)[0]
    skf = StratifiedKFold(k, shuffle=True, random_state=0)
    sc = []
    for _, te in skf.split(ver, y[ver]):
        q = ver[te]; tr = np.setdiff1d(np.arange(len(y)), q)
        w = np.where(chk[tr], 1.0, wun)
        m = model() if model else LogisticRegression(C=C, max_iter=300)
        m.fit(X[tr], y[tr], sample_weight=w)
        p = np.zeros((len(q), 41)); p[:, m.classes_] = m.predict_proba(X[q])
        sc.append(kit.map3(df.label.values[q], p))
    return np.mean(sc)


if __name__ == "__main__":
    for name, X in [("bow", XB), ("fv", XF), ("clip", XCs * 0.05),
                    ("bow+clip", np.hstack([XB, XCs * 0.05])),
                    ("fv+clip", np.hstack([XF, XCs * 0.05])),
                    ("all", np.hstack([XB, XF, XCs * 0.05]))]:
        for C in [0.5, 2.0]:
            print(name, C, round(cv(X, C=C), 4), flush=True)
