# Project 4: "Listening Past the Noise"

This is our entry for an ML course Kaggle competition (`project4`): **41-class audio classification** scored by **MAP@3**.

- **Training data:** 5,604 clips. Only 620 have verified labels, and about half of the unverified labels are wrong.
- **Test data:** 1,592 clips, all with clean labels.
- **Allowed methods:** classical ML only. No neural nets, pretrained embeddings or external data.

Background documents:

| File | Contents |
|---|---|
| [`CONTEST.md`](CONTEST.md) | Problem statement, data fields, metric, rules and course deliverables |
| [`EDA.md`](EDA.md) | Exploratory analysis of the training set only (noise rate, durations, class balance) |
| [`ARENA_RESULTS.md`](ARENA_RESULTS.md) | Every model we tried, scored on a fixed offline protocol, plus what helped and what hurt |
| [`arena/critic/CRITIQUE.md`](arena/critic/CRITIQUE.md) | Independent review of the pipeline |

## Team

| Member | GitHub | Role |
|---|---|---|
| Aruhi (representative) | @aruhis10 | TBD |
| TBD | TBD | TBD |
| TBD | TBD | TBD |

TA: Parth (`krinew`)

## Submitted versions

Every Kaggle submission has a git tag (`git tag -n9` prints the details) and a row in [`SUBMISSIONS.md`](SUBMISSIONS.md). The commands to rebuild each file are in "Reproduce" below.

| Version / tag | Model | Offline MAP@3 (verified out-of-fold) | Public LB |
|---|---|---|---|
| v00 (not submitted) | Baseline: clip statistics + LogReg | 0.69–0.73 | — |
| `sub-v01-2026-11-24` | Blend of D (LDA-kNN + LogReg) and B (bag-of-audio-words + Fisher vectors + LogReg) | holdout 0.831 | 0.84247 |
| `sub-v02-2026-11-25` | Log-blend D .31 / B .47 / A .22 | 0.806 | 0.84774 |
| `sub-v03-2026-11-25` | Log-blend B .33 / A .11 / F .56 | 0.817 (holdout 0.832) | **0.84774** |
| `sub-v04-2026-11-25` | Level-2 stacker over B/A/F with prior shift | 0.832 | 0.84317 |
| `sub-v05-2026-11-25` | v03 with F on silence-trimmed, repeat-padded audio | 0.830 (holdout 0.8315) | 0.84423 |

The model letters (A, B, D, F) are the agent folders described under "Repository layout".

## Setup

Requires Python 3.10.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; use source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
kaggle competitions download project4 -p data
# unzip so you have data/train.csv, data/test.csv, data/sample_submission.csv
# and data/audio/audio/{train,test}/<id>.wav
```

## Reproduce a submission

Run these from the repo root.

**1. Build the feature caches.** Each audio folder takes about 10–15 minutes with 8 processes.

```bash
python arena/featurize.py data/audio/audio/train work/full_train/features 8
python arena/featurize.py data/audio/audio/test  work/test/features 8
```

v05 and later also need the silence-trimmed caches:

```bash
python arena/prep/featurize_trim.py data/audio/audio/train work/full_train_trim 8
python arena/prep/featurize_trim.py data/audio/audio/test  work/test_trim 8
```

**2. Train on the full training set and write the CSV:**

```bash
python src/predict_submission.py submissions/sub_v00_baseline_logreg.csv baseline:1
python src/predict_submission.py submissions/sub_v01_blend_DB.csv agent_D:1 agent_B:1 --mode prob
python src/predict_submission.py submissions/sub_v02_blend_DBA.csv agent_D:0.31 agent_B:0.47 agent_A:0.22 --mode log
python src/predict_submission.py submissions/sub_v03_blend_BAF.csv agent_B:0.33 agent_A:0.11 agent_F:0.56 --mode log
python src/predict_v04.py submissions/sub_v04_stack_BAF.csv     # also saves work/test_probs/{B,A,F}.npy
python src/predict_v05.py submissions/sub_v05_blend_BA_Ftrim.csv  # reuses B and A from v04, needs the trim caches
```

Every script checks the output against `sample_submission.csv`: 1,592 rows, ids in the same order, and 3 class codes per row.

## Offline evaluation

The test set is never used for model selection. We hold out **186 verified training clips** in `referee/` for honest checks. The remaining **sandbox** of 5,418 clips (434 of them verified) is used for 5-fold out-of-fold scoring.

```bash
# one-time: split the training set and build the sandbox caches
python arena/prepare.py
python arena/featurize.py arena/sandbox/audio arena/sandbox/features 8

# score a model out-of-fold on the 434 verified sandbox clips; saves arena/oof/<NAME>.npy
python arena/sandbox/kit.py arena/agent_F/solution.py F

# compare a blend against v03, or against v05
python arena/sandbox/gate.py B:.33 A:.11 F:.56
python arena/sandbox/vs_v05.py "B:.33 A:.11 F_pcen:.56"

# fit on the sandbox and score the hidden holdout
python arena/referee.py <agent>
```

`gate.py` and `vs_v05.py` report three MAP@3 versions:
- **plain:** the ordinary score on the verified clips.
- **trainmix:** each clip reweighted so the class mix matches the full training set.
- **uniform:** every class weighted equally.

## Repository layout

```
arena/
  featurize.py          shared features: log-mel + MFCC frames and 590 clip statistics
  prepare.py            holdout / sandbox split
  referee.py            holdout scoring with banned-import and leak checks
  sandbox/kit.py        data loaders, MAP@3, out-of-fold protocol
  agent_*/              one model per folder (solution.py + REPORT.md)
                        D: LR + LDA-kNN   B: bag-of-audio-words / Fisher vectors   A: frame features
                        F: D + modulation, temporal and harmonic/percussive blocks (best single model)
  blends/               blend loader and weight search
  prep/                 preprocessing variants: silence trim + repeat-pad, PCEN filter
  diag/                 error analysis: per-class scores, confusions, audio properties, listening lists
  event/                hit-timing and spectral-concentration features (tested, no gain)
  gbm/, dur/, critic/   LightGBM study, duration ablation, critique
src/                    full-train submission scripts
submissions/            every submitted CSV
eda/                    EDA script and figures
```

## Main findings

What helped:
- loudness-normalised log-mel statistics
- giving the noisy (unverified) rows a very low weight (0.03–0.1)
- LDA, then cosine kNN, blended with LogReg
- modulation and temporal features
- blending different feature representations

What did not help:
- cleaning labels with the model's own predictions
- large GBMs
- SVMs
- self-training
- shifting the class prior

Error analysis (`arena/diag/`):
- About 27% of clips are muffled or band-limited, and these score 0.75 against about 0.86 for full-band clips.
- The worst classes are C39, C35, C08 and C03.
- C03 (rapid bursts) is often confused with C27 (sparse explosions over time).
