"""Shared code for the final model, used by BOTH notebooks:

    notebooks/01_train_final.ipynb      training: features of the training clips, fitted encoders -> artifacts
    notebooks/02_inference_final.ipynb  inference: identical feature extraction on the test clips, the
                                        transductive models, post-processing -> submission.csv

Every feature is computed by the same function here for training and test clips, so the inference notebook
uses exactly the same feature-extraction code as the training notebook.

Final model = Kaggle submission sub-v16 (Prajeet's pk09a, public LB 0.87728):
  0.6 x mean over 9 feature seeds (42, 1..8) of v4ust
        (four-view LDA label propagation with class-precision seed weights and self-training, Medhansh;
         each seed = the average of its 5 cross-validation fold models, folds fixed at seed 42)
  + 0.4 x v09 graph (three-view LDA kNN graph label propagation, Aruhi)
  -> Sinkhorn class balancing (strength 0.5) -> +0.05 rank anchor toward final_top5 -> top-3 labels.

Code by team: arena/featurize.py, arena/prep/featurize_trim.py, arena/agent_F/feats.py, arena/clean/extract.py,
arena/graph/lp.py (Aruhi); medhansh/p4 (Medhansh); seed bag and mix (Prajeet, src/run_full_bag.sh,
src/make_bag_artifact.py, src/make_fixed_sub.py on prajeet/blend-fusion). Allowed libraries only.
"""
import os
import shutil
import subprocess
import sys
import time
import types

import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "medhansh"))
sys.path.insert(0, os.path.join(REPO, "arena", "agent_F"))
from p4 import features as PF  # noqa: E402  (Medhansh's clip features and frame codebook)
from p4.labels import build_training_rows  # noqa: E402
from p4.models import fit_predict  # noqa: E402
from p4.priors import reweight, sinkhorn_balance  # noqa: E402
import feats as TF  # noqa: E402  (the team's agent-F feature blocks)

CL = [f"C{i:02d}" for i in range(1, 42)]
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8]        # feature seeds of the v4ust bag (pk09a)
FOLD_SEED = 42
FV_K = 32
V4UST = dict(split=(1108, 3668, 4258), lda_weights="uniform", self_train=1)
CLASSREL_CFG = dict(w_checked=1.0, w_unchecked=1.0, inner_folds=5, em_rounds=2, em_init="observed",
                    filter_topk=3, relabel_conf=0.7, rel_power=1.0, cleaner="logreg", fast=False)
MIX, BALANCE, ANCHOR = 0.6, 0.5, 0.05
TEAM_ORDER = ["CLIP", "D", "MOD", "MF40", "TEMP", "HP"]


def log(msg, t0=None):
    print(msg + (f"  ({time.time() - t0:.0f}s)" if t0 is not None else ""), flush=True)


# ----------------------------------------------------------------------------------------------- data
def read_split(data_dir, split):
    df = pd.read_csv(os.path.join(data_dir, f"{split}.csv"), dtype={"id": str})
    audio_dir = os.path.join(data_dir, "audio", "audio", split)
    if not os.path.isdir(audio_dir):
        audio_dir = os.path.join(data_dir, "audio", split)
    return df, audio_dir


# ------------------------------------------------------------------------ feature extraction (shared)
def team_frame_cache(audio_dir, feat_dir, jobs, trim=False):
    """The team's frame cache (log-mel + MFCC per frame, clip statistics): arena/featurize.py, or
    arena/prep/featurize_trim.py on silence-trimmed, repeat-padded audio (top_db 40, min 1 s)."""
    script = os.path.join(REPO, "arena", "prep", "featurize_trim.py") if trim else os.path.join(REPO, "arena", "featurize.py")
    if not os.path.exists(os.path.join(feat_dir, "clip_features.csv")):
        subprocess.run([sys.executable, "-I", script, audio_dir, feat_dir, str(jobs)], check=True)
    return feat_dir


def team_blocks(ids, audio_dir, feat_dir, jobs, cols=None):
    """Agent-F blocks CLIP 590 | D 323 | MOD 160 | MF40 100 | TEMP 20 | HP 13 (arena/agent_F/feats.py).
    `cols` pins the CLIP column order learned on the training clips."""
    b = TF.blocks(list(ids), audio_dir, feat_dir, n_jobs=jobs, cols=cols)
    return np.hstack([b[k] for k in TEAM_ORDER]).astype(np.float32), b["CLIP_cols"]


def clean_stats(split, jobs):
    """The team's clean per-clip statistics (arena/clean/extract.py --pad zero); the v09 graph's view C uses
    the columns that do not start with X_. The script reads <repo>/data/<split>.csv and its audio."""
    out = os.path.join(REPO, "work", "clean", f"{split}_zero_stats.pkl")
    if not os.path.exists(out):
        subprocess.run([sys.executable, "-I", os.path.join(REPO, "arena", "clean", "extract.py"),
                        "--split", split, "--pad", "zero", "--jobs", str(jobs)], check=True, cwd=REPO)
    return pd.read_pickle(out)


def my_clip_features(paths, jobs):
    """Medhansh's 1,012 clip features and the MFCC+delta frames (p4/features.py)."""
    return PF.extract_all(paths, n_jobs=jobs)


class FisherEncoder:
    """p4.features.fisher_vectors split into fit (training frames) and transform (any frames), with identical
    arithmetic: diagonal GMM over standardised frames, mean and variance gradients, power + L2 norm."""

    def __init__(self, k=FV_K, seed=0, max_frames=200_000):
        self.k, self.seed, self.max_frames = k, seed, max_frames

    def fit(self, frames_list):
        F = np.vstack([f for f in frames_list if len(f)])
        rng = np.random.default_rng(self.seed)
        if len(F) > self.max_frames:
            F = F[rng.choice(len(F), self.max_frames, replace=False)]
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-6
        self.gmm = GaussianMixture(self.k, covariance_type="diag", random_state=self.seed, max_iter=200,
                                   reg_covar=1e-4).fit((F - self.mu) / self.sd)
        return self

    def transform(self, frames_list):
        w, m, s = self.gmm.weights_, self.gmm.means_, np.sqrt(self.gmm.covariances_)
        d = len(self.mu)
        out = np.zeros((len(frames_list), 2 * self.k * d), np.float32)
        for i, f in enumerate(frames_list):
            if not len(f):
                continue
            x = (f - self.mu) / self.sd
            g = self.gmm.predict_proba(x)
            z = (x[:, None, :] - m[None]) / s[None]
            t = len(x)
            u = np.einsum("tk,tkd->kd", g, z) / (t * np.sqrt(w))[:, None]
            v = np.einsum("tk,tkd->kd", g, z ** 2 - 1) / (t * np.sqrt(2 * w))[:, None]
            fv = np.concatenate([u.ravel(), v.ravel()])
            fv = np.sign(fv) * np.sqrt(np.abs(fv))
            out[i] = fv / (np.linalg.norm(fv) + 1e-12)
        return out


def fit_frame_encoders(frames_train, seed):
    """Unsupervised encoders fitted on training frames only: bag-of-frames codebook and Fisher-vector GMM."""
    return PF.FrameCodebook(seed=seed).fit(frames_train), FisherEncoder(seed=seed).fit(frames_train)


def encode_frames(frames, encoders):
    cb, fv = encoders
    return np.hstack([cb.transform(frames), fv.transform(frames)]).astype(np.float32)


# ------------------------------------------------------------------------------------------- models
def v4ust_test_probs(Xtr_seed, y, checked, Xte_seed, seed):
    """One feature seed of v4ust: the 5 cross-validation fold models (folds fixed at 42), each fitted on the
    other 4 folds of checked clips + all unchecked clips (class-precision weights), predicting the held-out
    checked clips and the test clips together (transductive). Returns the fold-averaged test probabilities."""
    Xc, yc, Xu, ou = Xtr_seed[checked], y[checked], Xtr_seed[~checked], y[~checked]
    uniform = np.full(41, 1 / 41)
    tst = np.zeros((len(Xte_seed), 41))
    folds = StratifiedKFold(5, shuffle=True, random_state=FOLD_SEED).split(Xc, yc)
    for f, (tr, va) in enumerate(folds):
        Xf, yf, wf, _ = build_training_rows(Xc[tr], yc[tr], Xu, ou, 41, "classrel", dict(CLASSREL_CFG), seed=seed + f)
        outs, prior = fit_predict("ldaprop2.v4ust", Xf, yf, wf, [Xc[va], Xte_seed], 41, seed=seed + f,
                                  fast=False, params=dict(V4UST))
        tst += reweight(outs[1], prior, uniform) / 5
    return tst


def nz(p):
    p = np.clip(p, 1e-9, None)
    return p / p.sum(1, keepdims=True)


def graph_test_probs(work_dir, data_dir, Fall, Call, Tall, ids_all, n_train):
    """Aruhi's v09 graph (arena/graph/lp.py, vendored unchanged in notebooks/vendor): one LDA kNN graph per view
    (F, C, T), averaged, label spreading over train + test, settings of src/predict_v09_graph.py."""
    root = os.path.join(work_dir, "graph_root")
    g = os.path.join(root, "arena", "graph")
    os.makedirs(g, exist_ok=True)
    os.makedirs(os.path.join(root, "arena", "sandbox"), exist_ok=True)
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    vend = os.path.join(REPO, "notebooks", "vendor", "arena")
    shutil.copy(os.path.join(vend, "graph", "lp.py"), g)
    shutil.copy(os.path.join(vend, "sandbox", "kit.py"), os.path.join(root, "arena", "sandbox"))
    for split in ("train", "test"):
        shutil.copy(os.path.join(data_dir, f"{split}.csv"), os.path.join(root, "data"))
    np.savez(os.path.join(g, "_X_all.npz"), X=Fall, ids=np.array(ids_all, dtype=object), n_train=n_train)
    np.save(os.path.join(g, "_X2_all.npy"), Call)
    np.save(os.path.join(g, "_XT_all.npy"), Tall)
    sys.modules["gate"] = types.ModuleType("gate")  # lp imports it only for its own command-line runs
    sys.path.insert(0, g)
    sys.modules.pop("lp", None)
    import lp  # noqa: E402
    cfg = dict(lp.DEF, tag="v09", lam=0.05, rel=1, k=10, alpha=0.8, gamma=0.3, mu=1.0, view="F+C+T", pview="F")
    return lp.propagate(lp.graph_for(cfg, lp.CHK.copy()), lp.CHK.copy(), cfg)[lp.NTR:]


def final_labels(bag_probs, graph_probs, test_ids, anchor_csv):
    """pk09a's mix and post-processing (src/make_fixed_sub.py): 0.6 bag + 0.4 graph, Sinkhorn 0.5, then a
    0.05 rank anchor toward final_top5 for the clips that file covers."""
    tst = MIX * bag_probs + (1 - MIX) * nz(graph_probs)
    P = sinkhorn_balance(nz(tst), strength=BALANCE)
    R = np.zeros_like(P)
    anchor = pd.read_csv(anchor_csv, dtype={"id": str}).set_index("id")["label"]
    for i, cid in enumerate(test_ids):
        if cid in anchor.index:
            for r, c in enumerate(anchor[cid].split()):
                R[i, CL.index(c)] = [1, .45, .25][r]
    top = np.argsort(-(P + ANCHOR * R), 1)[:, :3]
    return pd.DataFrame({"id": list(test_ids), "label": [" ".join(CL[j] for j in r) for r in top]}), nz(tst)
