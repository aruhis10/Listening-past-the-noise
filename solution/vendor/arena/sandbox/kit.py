"""Shared toolkit for arena agents. Everything here works ONLY on the sandbox.

Contract every agent's solution.py must satisfy:
    def fit(train_df, audio_dir, feat_dir): ...            # train_df columns: id, label, checked
    def predict_proba(ids, audio_dir, feat_dir) -> np.ndarray of shape (len(ids), 41)
Columns of predict_proba follow kit.CLASSES order (C01..C41). The referee calls fit then
predict_proba on clips you have never seen (with their own audio_dir/feat_dir that have the
same layout as the sandbox: <audio_dir>/<id>.wav, <feat_dir>/clip_features.csv, <feat_dir>/frames/<id>.npy).
"""
import os, importlib.util, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

SANDBOX = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(SANDBOX, "audio")
FEAT_DIR = os.path.join(SANDBOX, "features")
CLASSES = [f"C{i:02d}" for i in range(1, 42)]
CIDX = {c: i for i, c in enumerate(CLASSES)}


def load_train():
    return pd.read_csv(os.path.join(SANDBOX, "train.csv"))


def load_clip_features(feat_dir=FEAT_DIR, ids=None):
    df = pd.read_csv(os.path.join(feat_dir, "clip_features.csv"))
    if ids is not None:
        df = df.set_index("id").loc[list(ids)].reset_index()
    return df


def load_frames(cid, feat_dir=FEAT_DIR):
    """(T, 148) float32: columns 0..127 log-mel (dB), 128..147 MFCC."""
    return np.load(os.path.join(feat_dir, "frames", cid + ".npy")).astype(np.float32)


def top3(proba):
    return np.argsort(-proba, axis=1)[:, :3]


def map3(y_true_labels, proba):
    y = np.array([CIDX[l] for l in y_true_labels])
    t3 = top3(proba)
    s = np.zeros(len(y))
    for k in range(3):
        s += (t3[:, k] == y) / (k + 1)
    return float(s.mean())


def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution_" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cv_eval(solution_path, k=5, seed=0, verbose=True):
    """Honest CV: each fold holds out a stratified slice of VERIFIED rows; those rows are
    removed from training entirely; MAP@3 is measured on them. Unverified rows always train."""
    df = load_train()
    ver = df[df.checked == 1].reset_index(drop=True)
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    scores = []
    for f, (_, te) in enumerate(skf.split(ver, ver.label)):
        q = ver.iloc[te]
        tr = df[~df.id.isin(q.id)].reset_index(drop=True)
        mod = load_solution(solution_path)
        t = time.time()
        mod.fit(tr, AUDIO_DIR, FEAT_DIR)
        p = mod.predict_proba(list(q.id), AUDIO_DIR, FEAT_DIR)
        assert p.shape == (len(q), 41)
        s = map3(q.label, p)
        scores.append(s)
        if verbose:
            print(f"fold {f}: MAP@3={s:.4f}  ({time.time()-t:.0f}s)", flush=True)
    if verbose:
        print(f"CV MAP@3 = {np.mean(scores):.4f} +- {np.std(scores):.4f}")
    return float(np.mean(scores)), scores


OOF_DIR = os.path.join(os.path.dirname(SANDBOX), "oof")


def prior_weights(labels):
    """Weights that re-balance verified eval clips to the class mix of the whole train set
    (verified rows over-represent 7 small classes)."""
    df = load_train()
    prior = df.label.value_counts(normalize=True)
    lab = pd.Series(list(labels))
    emp = lab.value_counts(normalize=True)
    return (lab.map(prior) / lab.map(emp)).values


def map3_per(y_true_labels, proba):
    y = np.array([CIDX[l] for l in y_true_labels]); t3 = top3(proba)
    return sum((t3[:, k] == y) / (k + 1) for k in range(3))


def scores(y_true_labels, proba):
    per = map3_per(y_true_labels, proba); w = prior_weights(y_true_labels)
    return float(per.mean()), float((per * w).sum() / w.sum())


def oof_eval(solution_path, name, k=5, seed=0):
    """Same folds as cv_eval. Saves OOF probs for all verified sandbox rows to arena/oof/<name>.npy
    (row order = arena/oof/ids.csv) and prints plain + prior-corrected MAP@3."""
    os.makedirs(OOF_DIR, exist_ok=True)
    df = load_train()
    ver = df[df.checked == 1].reset_index(drop=True)
    ver[["id", "label"]].to_csv(os.path.join(OOF_DIR, "ids.csv"), index=False)
    oof = np.zeros((len(ver), 41))
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(skf.split(ver, ver.label)):
        q = ver.iloc[te]
        tr = df[~df.id.isin(q.id)].reset_index(drop=True)
        mod = load_solution(solution_path)
        t = time.time()
        mod.fit(tr, AUDIO_DIR, FEAT_DIR)
        p = np.asarray(mod.predict_proba(list(q.id), AUDIO_DIR, FEAT_DIR), float)
        oof[te] = p / p.sum(1, keepdims=True)
        print(f"[{name}] fold {f}: MAP@3={map3(q.label, p):.4f} ({time.time()-t:.0f}s)", flush=True)
    np.save(os.path.join(OOF_DIR, name + ".npy"), oof)
    m, mp = scores(ver.label, oof)
    print(f"[{name}] OOF MAP@3 = {m:.4f} | prior-corrected = {mp:.4f}", flush=True)
    return m, mp


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and not sys.argv[2].isdigit():
        oof_eval(sys.argv[1], sys.argv[2])
    else:
        cv_eval(sys.argv[1], k=int(sys.argv[2]) if len(sys.argv) > 2 else 5)
