"""OOF sweep on the kit folds (verified sandbox rows held out, unverified always train) for the tree recipe."""
import sys, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier
sys.path.insert(0, "arena/sandbox"); sys.path.insert(0, "arena/trees"); import kit
from corrsel import CorrSelect
from em_labels import em_weights
z = np.load("arena/trees/_X_sandbox.npz", allow_pickle=True); X = z["X"]
df = kit.load_train(); y = df.label.map(kit.CIDX).values; ver = (df.checked == 1).values
vid = np.flatnonzero(ver); vlab = df.label.values[vid]
K = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ROUNDS = [100, 200, 400, 700]
oof = {k: np.zeros((len(vid), 41)) for k in ["ET_flat", "ET_em", "ET_em_bal"] + [f"LGB_em_{r}" for r in ROUNDS] + ["LGB_flat_400"]}
for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(vid, vlab)):
    t = time.time(); q = vid[te]; trm = np.ones(len(y), bool); trm[q] = False; tr = np.flatnonzero(trm)
    sel = CorrSelect(K=K).fit(X[tr], y[tr], ver[tr]); Ztr, Zte = sel.transform(X[tr]), sel.transform(X[q])
    w_em, rho = em_weights(Ztr, y[tr], ver[tr]); w_flat = np.where(ver[tr], 1, .05)
    print(f"fold {f}: kept {len(sel.sel)} ({sel.n_der} derived); EM mean w_unv {w_em[~ver[tr]].mean():.3f}, rho mean {rho.mean():.2f}", flush=True)
    def put(name, P, cls): pp = np.zeros((len(q), 41)); pp[:, cls] = P; oof[name][te] = pp
    for name, w, cw in [("ET_flat", w_flat, None), ("ET_em", w_em, None), ("ET_em_bal", w_em, "balanced_subsample")]:
        m = ExtraTreesClassifier(800, max_features="sqrt", min_samples_leaf=2, n_jobs=6, class_weight=cw, random_state=0).fit(Ztr, y[tr], sample_weight=w)
        put(name, m.predict_proba(Zte), m.classes_)
    for name, w in [("em", w_em), ("flat", w_flat)]:
        m = lgb.LGBMClassifier(n_estimators=max(ROUNDS) if name == "em" else 400, learning_rate=.05, num_leaves=15, min_child_samples=10,
                               colsample_bytree=.3, subsample=.8, subsample_freq=1, reg_lambda=5, max_bin=63, verbose=-1, n_jobs=6).fit(Ztr, y[tr], sample_weight=w)
        for r in (ROUNDS if name == "em" else [400]): put(f"LGB_{name}_{r}", m.predict_proba(Zte, num_iteration=r), m.classes_)
    print(f"  fold {f} done {time.time()-t:.0f}s | " + " ".join(f"{k} {kit.map3(vlab[te], v[te]):.3f}" for k, v in oof.items()), flush=True)
print(f"\n=== OOF MAP@3, K={K} (plain / prior-corrected) ===")
for k, v in oof.items():
    m, mp = kit.scores(vlab, v); print(f"{k:14s} {m:.4f} / {mp:.4f}"); np.save(f"arena/oof/T{K}_{k}.npy", v)
best_l = max([k for k in oof if k.startswith("LGB_em")], key=lambda k: kit.map3(vlab, oof[k]))
for et in ["ET_em", "ET_em_bal"]:
    P = (oof[et] + oof[best_l]) / 2; m, mp = kit.scores(vlab, P); print(f"avg {et}+{best_l}: {m:.4f} / {mp:.4f}"); np.save(f"arena/oof/T{K}_avg_{et}.npy", P)
