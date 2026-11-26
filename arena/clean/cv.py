"""Ablation ladder on the kit folds (5-fold over verified sandbox rows; unverified rows always train; holdout untouched).
python arena/clean/cv.py TAG key=value ...
  keys: pad=zero|repeat  groups=base|base+mod|base+mod+bw  model=lgb|xgb|rf  wc=<checked weight, unchecked=1>
        beta=<class-balance exponent>  noise=0|1  seeds=1  rounds=300,600,1000  r0=1 (MFCC mean/std only)"""
import os, sys, time, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import f_classif
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox")); sys.path.insert(0, HERE)
import kit, gate, noise  # noqa


def load(pad, split="train"):
    return pd.read_pickle(os.path.join(ROOT, "work", "clean", f"{split}_{pad}_stats.pkl"))


def columns(df, groups, r0=False):
    if r0:
        return [c for c in df.columns if c.startswith("mfcc_") and (c.endswith("_mean") or c.endswith("_std"))]
    g = groups.split("+"); cols = [c for c in df.columns if not c.startswith("X_")]
    if "mod" in g: cols += [c for c in df.columns if c.startswith("X_MOD")]
    if "bw" in g: cols += [c for c in df.columns if c.startswith("X_BW")]
    return cols


def corr_prune(X, y, ver, r=0.95):
    """Correlation-matrix pruning: drop a feature if |r| > 0.95 with a kept, more discriminative (ANOVA-F) one."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9); F = np.nan_to_num(f_classif(Z[ver], y[ver])[0])
    order = np.argsort(-F); order = order[X[:, order].std(0) > 1e-9]
    C = np.abs(np.corrcoef(Z[ver][:, order].T)); keep = []
    for a in range(len(order)):
        if not keep or C[a, keep].max() <= r: keep.append(a)
    return order[keep]


def train_rows(y, ver, cfg, Z):
    """(row index, label, weight): checked weighting, optional soft labels (row expansion), class balancing."""
    wu = 1.0 / cfg["wc"]; idx = [np.flatnonzero(ver)]; lab = [y[ver]]; w = [np.ones(ver.sum())]; info = {}
    if cfg["noise"]:
        P, rec = noise.judge_probs(Z, y, ver); Q, info = noise.soft_labels(P, y, ver, rec)
        ui = np.flatnonzero(~ver); top = np.argsort(-Q, 1)[:, :3]
        for k in range(3):
            idx.append(ui); lab.append(top[:, k]); w.append(wu * Q[np.arange(len(ui)), top[:, k]])
    elif cfg.get("rel"):
        # Group 13 cleaner: checked-only teacher ranks the given label -> reliability 1 / .5 / .25 / .05
        P, _ = noise.judge_probs(Z, y, ver); ui = np.flatnonzero(~ver)
        rank = (P[ui] > P[ui, y[ui]][:, None]).sum(1); relw = np.select([rank == 0, rank == 1, rank == 2], [1., .5, .25], .05)
        info = dict(rel_mean=float(relw.mean()), top1_agree=float((rank == 0).mean()))
        idx.append(ui); lab.append(y[ui]); w.append(wu * relw)
    else:
        idx.append(np.flatnonzero(~ver)); lab.append(y[~ver]); w.append(np.full((~ver).sum(), wu))
    R, Y, W = map(np.concatenate, (idx, lab, w)); keep = W > 1e-3; R, Y, W = R[keep], Y[keep], W[keep]
    if cfg["beta"] > 0:
        eff = np.bincount(Y, weights=W, minlength=41) + 1e-9; cw = eff ** -cfg["beta"]
        tot = W.sum(); W = W * cw[Y]; W *= tot / W.sum()
    return R, Y, W, info


def fit_predict(Xtr, Y, W, Xte, cfg, seed):
    rounds = cfg["rounds"]
    if cfg["model"] == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=max(rounds), learning_rate=.05, num_leaves=31, min_child_samples=20,
                               colsample_bytree=.3, subsample=.8, subsample_freq=1, reg_lambda=1, max_bin=63,
                               verbose=-1, n_jobs=6, random_state=seed).fit(Xtr, Y, sample_weight=W)
        return {r: (m.predict_proba(Xte, num_iteration=r), m.classes_) for r in rounds}
    if cfg["model"] == "xgb":
        import xgboost as xgb
        cls = np.unique(Y); mp = np.full(41, -1); mp[cls] = np.arange(len(cls))
        m = xgb.XGBClassifier(n_estimators=max(rounds), learning_rate=.05, max_depth=6, colsample_bytree=.3, subsample=.8,
                              tree_method="hist", max_bin=64, n_jobs=6, random_state=seed, verbosity=0).fit(Xtr, mp[Y], sample_weight=W)
        return {r: (m.predict_proba(Xte, iteration_range=(0, r)), cls) for r in rounds}
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(1000, max_features="sqrt", class_weight="balanced_subsample", n_jobs=6,
                               random_state=seed).fit(Xtr, Y, sample_weight=W)
    return {0: (m.predict_proba(Xte), m.classes_)}


def run(tag, cfg):
    df = load(cfg["pad"]); sb = kit.load_train(); df = df.loc[sb.id]; cols = columns(df, cfg["groups"], cfg["r0"])
    X = df[cols].values.astype(np.float32); y = sb.label.map(kit.CIDX).values; ver = (sb.checked == 1).values
    vid = np.flatnonzero(ver); vlab = sb.label.values[vid]; keys = cfg["rounds"] if cfg["model"] != "rf" else [0]
    oof = {r: np.zeros((len(vid), 41)) for r in keys}; t0 = time.time()
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(vid, vlab)):
        q = vid[te]; trm = np.ones(len(y), bool); trm[q] = False; tr = np.flatnonzero(trm)
        keep = corr_prune(X[tr], y[tr], ver[tr]) if not cfg["r0"] else np.arange(X.shape[1])
        Xtr, Xte = X[tr][:, keep], X[q][:, keep]
        Ztr = np.clip((Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-9), -6, 6)
        R, Y, W, info = train_rows(y[tr], ver[tr], cfg, Ztr)
        for s in range(cfg["seeds"]):
            for r, (p, cls) in fit_predict(Xtr[R], Y, W, Xte, cfg, s).items():
                pp = np.zeros((len(q), 41)); pp[:, cls] = p; oof[r][te] += pp / cfg["seeds"]
        inf = {k: round(v, 3) for k, v in info.items()}
        print(f"[{tag}] fold {f}: {len(keep)} feats, {len(R)} rows {inf} | "
              + " ".join(f"r{r}:{kit.map3(vlab[te], oof[r][te]):.3f}" for r in keys) + f" ({time.time()-t0:.0f}s)", flush=True)
    for r in keys:
        m = gate.metrics(gate.per(oof[r])); np.save(os.path.join(kit.OOF_DIR, f"C_{tag}_r{r}.npy"), oof[r])
        print(f"[{tag}] rounds {r}: plain {m[0]:.4f} trainmix {m[1]:.4f} uniform {m[2]:.4f}", flush=True)


if __name__ == "__main__":
    cfg = dict(pad="zero", groups="base", model="lgb", wc=1.0, beta=0.0, noise="0", rel="0", seeds=1, rounds="300,600,1000", r0="0")
    tag = sys.argv[1]
    for kv in sys.argv[2:]:
        k, v = kv.split("="); cfg[k] = v if isinstance(cfg[k], str) else type(cfg[k])(v)
    cfg["rounds"] = [int(x) for x in str(cfg["rounds"]).split(",")]
    cfg["r0"] = bool(int(cfg["r0"])); cfg["noise"] = bool(int(cfg["noise"])); cfg["rel"] = bool(int(cfg["rel"]))
    print(tag, cfg, flush=True); run(tag, cfg)
