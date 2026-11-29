"""Write a self-contained Final_Code.ipynb: every module the final model needs is written out by %%writefile
cells, then the training and inference steps run in one notebook and write the submission CSV."""
import os
import sys

import nbformat as nbf

repo, out = sys.argv[1], sys.argv[2]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SRC = "final_code_src"

FILES = [  # (path inside the repo, who wrote it)
    ("arena/featurize.py", "Aruhi"), ("arena/prep/featurize_trim.py", "Aruhi"),
    ("arena/agent_F/feats.py", "Aruhi"), ("arena/clean/extract.py", "Aruhi"),
    ("notebooks/vendor/arena/graph/lp.py", "Aruhi"), ("notebooks/vendor/arena/sandbox/kit.py", "Aruhi"),
    ("medhansh/p4/__init__.py", "Medhansh"), ("medhansh/p4/metrics.py", "Medhansh"),
    ("medhansh/p4/priors.py", "Medhansh"), ("medhansh/p4/features.py", "Medhansh"),
    ("medhansh/p4/models.py", "Medhansh"), ("medhansh/p4/labels.py", "Medhansh"),
    ("notebooks/final_pipeline.py", "Medhansh (pk09a recipe by Prajeet)"),
    ("medhansh/final/final_top5_uniform_bal0.5.csv", "Medhansh (sub-v10 test predictions, used as the rank anchor)"),
]

cells = [md("""# ML Project 4 - *Listening Past the Noise* - Final Code (group_21)

**Team group_21:** Aruhi Sharma (group representative), Prajeet Kumar, Medhansh Milind Singh.
**Final Kaggle submission:** `sub-v17` (public leaderboard MAP@3 **0.87728**), whose CSV is `Inference_Test.csv`.
**Repository:** https://github.com/aruhis10/ml-project-p4 (branch `medhansh/noisy-label-pipeline`, tag `sub-v17-2026-11-27`).

This notebook is self-contained. Section 1 writes every module the final model uses to `final_code_src/`.
Section 2 is training: it extracts the training clips' features, fits the unsupervised frame encoders and
saves the artifacts. Section 3 is inference: it loads the artifacts, runs **the same feature-extraction
functions** on the test clips, runs the model and writes the submission CSV. Only the competition data is
needed: `data/` next to this notebook, `../data`, the folder in the `P4_DATA` environment variable, or the
attached competition on Kaggle.

**Final model** (pk09a recipe):
- **0.6 × v4ust seed bag.** Four-view LDA label propagation: our clip features + bag-of-frames, Fisher
  vectors, team clip statistics and team frame blocks. Seed weights come from class precision, and the
  model uses self-training. It is averaged over 9 feature seeds, each the average of 5 cross-validation
  fold models.
- **0.4 × v09 graph.** Three-view LDA kNN graph label propagation: team features, clean statistics, and
  team features on silence-trimmed audio.
- **Post-processing.** Sinkhorn class balancing (0.5), then a 0.05 rank anchor toward our earlier
  submission v10, then the top-3 labels.

Allowed libraries only (numpy, pandas, scipy, scikit-learn, librosa, soundfile, joblib). No external data,
no pretrained models. On 18 CPU cores, training takes about 24 min and inference about 9 min."""),
         md("## 1. Code\nModules written to `final_code_src/` (team code by Aruhi; `p4` and the final pipeline by "
            "Medhansh; the seed-bag mix by Prajeet)."),
         code("import os\nfor d in " + repr(sorted({os.path.dirname(f"{SRC}/{p}") for p, _ in FILES}))
              + ":\n    os.makedirs(d, exist_ok=True)\nprint('folders ready')")]
for path, who in FILES:
    with open(os.path.join(repo, path), encoding="utf-8") as fh:
        body = fh.read().replace("\r\n", "\n")
    cells.append(code(f"%%writefile {SRC}/{path}\n# {path} ({who})\n{body}" if path.endswith(".py")
                      else f"%%writefile {SRC}/{path}\n{body}"))

CONFIG = '''import os, sys, time, shutil, subprocess
import joblib, numpy as np, pandas as pd

SRC = os.path.abspath("final_code_src")                # the code written in section 1
ON_KAGGLE = os.path.exists("/kaggle/input")
if ON_KAGGLE:
    SKIP = {"repo", "features", "work", "_cache", "graph_root", "frames", "audio", "final_code_src"}
    def find(name):                                    # folder under /kaggle/input that holds `name`
        for root, dirs, files in os.walk("/kaggle/input"):
            if name in files:
                return root
            dirs[:] = [d for d in dirs if d not in SKIP]
        raise FileNotFoundError(name)
    DATA_DIR = find("sample_submission.csv")
    OUT_DIR = "/kaggle/working"
else:
    cands = [os.environ.get("P4_DATA", ""), "data", os.path.join("..", "data")]
    DATA_DIR = next(os.path.abspath(c) for c in cands if c and os.path.exists(os.path.join(c, "sample_submission.csv")))
    OUT_DIR = os.path.abspath("final_outputs")
link = os.path.join(SRC, "data")                       # the team extractors read <code>/data/...
if not os.path.exists(link):
    try:
        os.symlink(DATA_DIR, link, target_is_directory=True)
    except OSError:                                    # Windows without symlink rights: a directory junction
        subprocess.run(["cmd", "/c", "mklink", "/J", link, DATA_DIR], check=True, capture_output=True)
ART_DIR = os.path.join(OUT_DIR, "artifacts")           # everything inference needs
WORK_DIR = os.path.join(OUT_DIR, "features")           # intermediate feature caches
os.makedirs(ART_DIR, exist_ok=True); os.makedirs(WORK_DIR, exist_ok=True)
JOBS = max(1, (os.cpu_count() or 4) - 2)
sys.path.insert(0, os.path.join(SRC, "notebooks"))
import final_pipeline as FP
print("data", DATA_DIR, "| outputs", OUT_DIR, "| jobs", JOBS)'''

cells += [
    md("## 2. Training\nFeatures of the 5,604 training clips and the unsupervised frame encoders; everything inference "
       "needs is saved to `artifacts/` with `joblib` (on Kaggle, `/kaggle/working/artifacts`, the notebook's output)."),
    code(CONFIG),
    code('''T0 = time.time()
train, train_audio = FP.read_split(DATA_DIR, "train")
ids = train["id"].tolist()
classes = np.array(sorted(train["label"].unique())); assert list(classes) == FP.CL
y = np.searchsorted(classes, train["label"].values)
checked = train["checked"].values == 1
print(f"{len(ids)} training clips, {checked.sum()} checked (verified labels), {len(classes)} classes")'''),
    md("### 2.1 Team agent-F features (view F; also the v4ust team views)"),
    code('''t = time.time()
fdir = FP.team_frame_cache(train_audio, os.path.join(WORK_DIR, "teamF", "train"), JOBS)
XF, F_cols = FP.team_blocks(ids, train_audio, fdir, JOBS)
FP.log(f"team F train {XF.shape}", t)'''),
    md("### 2.2 Team agent-F features on silence-trimmed audio (view T)"),
    code('''t = time.time()
tdir = FP.team_frame_cache(train_audio, os.path.join(WORK_DIR, "teamT", "train"), JOBS, trim=True)
XT, T_cols = FP.team_blocks(ids, train_audio, tdir, JOBS)
FP.log(f"team T train {XT.shape}", t)'''),
    md("### 2.3 Clean per-clip statistics (view C)"),
    code('''t = time.time()
C = FP.clean_stats("train", JOBS).loc[ids]
C_cols = [c for c in C.columns if not c.startswith("X_")]
XC = C[C_cols].values.astype(np.float32); assert np.isfinite(XC).all()
FP.log(f"clean stats train {XC.shape}", t)'''),
    md("### 2.4 Our clip features and frames; frame encoders per feature seed"),
    code('''t = time.time()
paths = [os.path.join(train_audio, i + ".wav") for i in ids]
Xmy, frames = FP.my_clip_features(paths, JOBS)
FP.log(f"our clip features {Xmy.shape}, {sum(len(f) for f in frames)} frames", t)
encoders, enc_train = {}, {}
for s in FP.SEEDS:
    t = time.time()
    encoders[s] = FP.fit_frame_encoders(frames, s)        # unsupervised, training audio only
    enc_train[s] = FP.encode_frames(frames, encoders[s])   # bag-of-frames 96 + Fisher vectors 2,560
    FP.log(f"seed {s}: encoders fitted, train encoding {enc_train[s].shape}", t)
del frames'''),
    md("### 2.5 Save the trained artifacts"),
    code('''joblib.dump(dict(ids=ids, y=y, checked=checked, classes=list(classes)), os.path.join(ART_DIR, "train_meta.joblib"))
joblib.dump(dict(XF=XF, F_cols=F_cols, XT=XT, T_cols=T_cols, XC=XC, C_cols=C_cols, Xmy=Xmy),
            os.path.join(ART_DIR, "train_features.joblib"))
joblib.dump(encoders, os.path.join(ART_DIR, "frame_encoders.joblib"))
joblib.dump(enc_train, os.path.join(ART_DIR, "train_frame_encodings.joblib"))
shutil.copy(os.path.join(SRC, "medhansh", "final", "final_top5_uniform_bal0.5.csv"), os.path.join(ART_DIR, "anchor_final_top5.csv"))
for f in sorted(os.listdir(ART_DIR)):
    print(f"{f:34s} {os.path.getsize(os.path.join(ART_DIR, f)) / 2**20:8.1f} MB")
FP.log("training done", T0)'''),
    md("## 3. Inference\nLoads the artifacts, extracts the test clips' features with the same functions, runs the "
       "transductive models (the graphs span training and test clips) and writes the submission CSV. Timed."),
    code('''T0 = time.time()
meta = joblib.load(os.path.join(ART_DIR, "train_meta.joblib"))
trf = joblib.load(os.path.join(ART_DIR, "train_features.joblib"))
encoders = joblib.load(os.path.join(ART_DIR, "frame_encoders.joblib"))
enc_train = joblib.load(os.path.join(ART_DIR, "train_frame_encodings.joblib"))
y, checked = np.asarray(meta["y"]), np.asarray(meta["checked"])
test, test_audio = FP.read_split(DATA_DIR, "test")
tids = test["id"].tolist()
print(f"{len(meta['ids'])} training clips from the artifacts, {len(tids)} test clips")'''),
    md("### 3.1 Test features (identical extraction code)"),
    code('''t = time.time()
fdir = FP.team_frame_cache(test_audio, os.path.join(WORK_DIR, "teamF", "test"), JOBS)
XF_te, _ = FP.team_blocks(tids, test_audio, fdir, JOBS, cols=trf["F_cols"])
tdir = FP.team_frame_cache(test_audio, os.path.join(WORK_DIR, "teamT", "test"), JOBS, trim=True)
XT_te, _ = FP.team_blocks(tids, test_audio, tdir, JOBS, cols=trf["T_cols"])
C_te = FP.clean_stats("test", JOBS).loc[tids]
XC_te = C_te[trf["C_cols"]].values.astype(np.float32); assert np.isfinite(XC_te).all()
Xmy_te, frames_te = FP.my_clip_features([os.path.join(test_audio, i + ".wav") for i in tids], JOBS)
enc_te = {s: FP.encode_frames(frames_te, encoders[s]) for s in FP.SEEDS}
del frames_te
FP.log(f"test features: team F {XF_te.shape}, team T {XT_te.shape}, clean {XC_te.shape}, ours {Xmy_te.shape}", t)
T_FEAT = time.time() - t'''),
    md("### 3.2 v4ust seed bag (9 feature seeds x 5 fold models)"),
    code('''from joblib import Parallel, delayed
t = time.time()
def one_seed(s):
    Xtr = np.hstack([trf["Xmy"], enc_train[s], trf["XF"]])   # ours+BoF 1108 | FV 2560 | team clip 590 | team frames 616
    Xte = np.hstack([Xmy_te, enc_te[s], XF_te])
    return FP.nz(FP.v4ust_test_probs(Xtr, y, checked, Xte, s))
bag = Parallel(n_jobs=min(len(FP.SEEDS), max(1, JOBS // 3)))(delayed(one_seed)(s) for s in FP.SEEDS)
bag_probs = sum(bag) / len(bag)
FP.log(f"v4ust bag of {len(bag)} seeds", t)'''),
    md("### 3.3 v09 graph"),
    code('''t = time.time()
G = FP.graph_test_probs(WORK_DIR, DATA_DIR, np.vstack([trf["XF"], XF_te]), np.vstack([trf["XC"], XC_te]),
                        np.vstack([trf["XT"], XT_te]), list(meta["ids"]) + tids, len(meta["ids"]))
FP.log(f"v09 graph test probabilities {G.shape}", t)'''),
    md("### 3.4 Mix, post-processing and the submission CSV"),
    code('''sub, final_probs = FP.final_labels(bag_probs, G, tids, os.path.join(ART_DIR, "anchor_final_top5.csv"))
ss = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"), dtype={"id": str})
assert list(sub.columns) == list(ss.columns) and set(sub["id"]) == set(ss["id"]) and len(sub) == len(ss)
assert sub["label"].map(lambda s: len(set(s.split())) == 3).all()
sub.to_csv(os.path.join(OUT_DIR, "submission.csv"), index=False)
np.save(os.path.join(OUT_DIR, "test_probabilities.npy"), final_probs)
T_ALL = time.time() - T0
print(f"inference total {T_ALL / 60:.1f} min (test features {T_FEAT / 60:.1f} min) on {os.cpu_count()} CPUs")
print(sub.head())
if os.path.exists("Inference_Test.csv"):               # the submitted file (sub-v17), shipped next to this notebook
    o = pd.read_csv("Inference_Test.csv", dtype={"id": str}).set_index("id")["label"].loc[sub["id"]]
    t1 = np.mean(sub["label"].str.split().str[0].values == o.str.split().str[0].values)
    t3 = np.mean([len(set(a.split()) & set(b.split())) / 3 for a, b in zip(sub["label"], o)])
    print(f"vs Inference_Test.csv (submitted sub-v17): top-1 same {t1:.3f}, top-3 overlap {t3:.3f}")'''),
    md("""## 4. Results

| Version | Kaggle submission | Public MAP@3 |
|---|---|---|
| First team blend (agents D + B) | sub-v01 | 0.84247 |
| Graph label propagation, 2 views | sub-v08 | 0.85689 |
| Four-view LDA label propagation, top-5 average | sub-v10 | 0.87025 |
| Nested greedy blend of 14 models | pk07 (v13) | 0.87236 |
| v4ust seed bag (5) + v09 graph | pk08g (v15) | 0.87376 |
| v4ust seed bag (9) + v09 graph | sub-v16 | 0.87728 |
| **This notebook's output (final submission)** | **sub-v17** | **0.87728** |

The submitted `Inference_Test.csv` was produced by this code. A fresh run re-fits the random frame encoders
(GMM, k-means), so it can differ from the submitted file on a few clips; section 3.4 prints the agreement.
`Project_Report.pdf` covers the approach, the models tried and the analysis."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                   "language": "python"}})
nbf.write(nb, out)
print(f"wrote {out}: {len(cells)} cells, {len(FILES)} inlined files")
