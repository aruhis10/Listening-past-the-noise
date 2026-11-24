"""Quick harness: cache per-fold raw blocks (codebooks refit per fold on train rows), then sweep
classifier / self-training settings on cached blocks. Same folds as kit.oof_eval."""
import os, sys, time, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sandbox")); sys.path.insert(0, HERE)
import kit
import solution as S
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

CDIR = os.path.join(HERE, "cache"); os.makedirs(CDIR, exist_ok=True)
df = kit.load_train()
ver = df[df.checked == 1].reset_index(drop=True)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=0).split(ver, ver.label))


def build(f, tag="v1"):
    fn = os.path.join(CDIR, f"{tag}_f{f}.npz")
    if os.path.exists(fn):
        return
    te = FOLDS[f][1]; q = ver.iloc[te]
    tr = df[~df.id.isin(q.id)].reset_index(drop=True)
    t = time.time()
    S._STATE.clear()
    S._STATE["cols"] = list(pd.read_csv(os.path.join(kit.FEAT_DIR, "clip_features.csv"), nrows=1).set_index("id").columns)
    frames, _ = S._load_many(list(tr.id), kit.FEAT_DIR)
    S._STATE["cb"] = S._fit_codebooks(frames)
    t1 = time.time()
    Btr = S.raw_blocks(list(tr.id), kit.FEAT_DIR)
    Bq = S.raw_blocks(list(q.id), kit.FEAT_DIR)
    np.savez(fn, **{"tr_" + k: v.astype(np.float32) for k, v in Btr.items()},
             **{"q_" + k: v.astype(np.float32) for k, v in Bq.items()},
             y=np.array([kit.CIDX[l] for l in tr.label]), unver=(tr.checked.values != 1),
             yq=np.array([kit.CIDX[l] for l in q.label]))
    print(f"fold {f} built: codebooks {t1-t:.0f}s, total {time.time()-t:.0f}s", flush=True)


def load(f, tag="v1"):
    z = np.load(os.path.join(CDIR, f"{tag}_f{f}.npz"))
    Btr = {k[3:]: z[k].astype(np.float64) for k in z.files if k.startswith("tr_")}
    Bq = {k[2:]: z[k].astype(np.float64) for k in z.files if k.startswith("q_")}
    return Btr, Bq, z["y"], z["unver"], z["yq"]


def run(cfg, tag="v1", folds=range(5), verbose=False):
    S.CFG.update(cfg)
    oof = {}; base = {}; parts = {}
    for f in folds:
        Btr, Bq, y, unver, yq = load(f, tag)
        sc = StandardScaler().fit(Btr["stat"])
        X1, A = S.assemble(Btr, sc); X1q, Aq = S.assemble(Bq, sc)
        fit_fn, pred_fn = S._make_fns(None)
        Xtr = (X1, A, unver[:, None].astype(float)); Xq = (X1q, Aq, np.zeros((len(yq), 1)))
        Y = np.eye(41)[y]; w = np.ones(len(y))
        m = fit_fn(Xtr, Y, w)
        P, pp = S.base_predict(m, X1q, Aq)
        base[f] = P; parts[f] = pp
        if S.CFG["ST"]:
            oof[f] = S.self_train(fit_fn, pred_fn, Xtr, Y, w, Xq, S.CFG["ST_TAU"], S.CFG["ST_W"],
                                  S.CFG["ST_ROUNDS"], S.CFG.get("ST_SOFT", False))
    return base, parts, oof


def score(Pd, folds=range(5)):
    oof = np.zeros((len(ver), 41)); idx = []
    for f in folds:
        oof[FOLDS[f][1]] = Pd[f]; idx += list(FOLDS[f][1])
    idx = np.array(sorted(idx))
    lab = ver.label.values[idx]
    per = kit.map3_per(lab, oof[idx]); w = kit.prior_weights(lab)
    return round(float(per.mean()), 4), round(float((per * w).sum() / w.sum()), 4)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for f in range(5):
            build(f, sys.argv[2] if len(sys.argv) > 2 else "v1")
