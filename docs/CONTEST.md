# ML Project 4: "Listening Past the Noise"

Kaggle: https://www.kaggle.com/competitions/project4
Repo: https://github.com/aruhis10/ml-project-p4

> Source: the competition pages pulled via the Kaggle API on 2026-11-24, `Project-Instructions.pdf`, and our own inspection of the downloaded data.

---

## 1. Key facts

| | |
|---|---|
| **Task** | Audio classification with **noisy labels**. Each clip gets one of 41 categories (`C01`–`C41`) |
| **Metric** | **MAP@3** (Mean Average Precision at 3) |
| **Submission** | `id,label`. `label` holds 1–3 category codes separated by spaces, most likely first |
| **Kaggle deadline** | **2026-11-26 18:30 UTC = 27 Nov 2026, 00:00 IST** (so really the night of **26 Nov** IST) |
| **Daily submission limit** | 5 per day |
| **Max team size** | 10 |
| **Presentation** | 10 Dec 2026 |

---

## 2. Problem statement

> *"Participants are required to build models that classify short audio recordings into their correct sound categories. The challenge is to learn effectively from a training dataset in which only a small subset of labels has been verified, while the remaining labels may contain errors."*

In short:
- Each recording belongs to **exactly one** category.
- Training labels are **mostly unverified and may be wrong**. Only the `checked = 1` rows are guaranteed correct.
- **Test labels are clean**, so a model that copies the label noise loses points.
- What we actually have to solve is **learning from noisy and partly labelled data**, using classical ML models only (see Rules).

---

## 3. Data

Downloaded to `data/` (about 1.6 GB zipped). It is **not committed to git**; see `.gitignore`.

```
data/
├── train.csv               5,604 rows
├── test.csv                1,592 rows
├── sample_submission.csv   1,592 rows
└── audio/audio/
    ├── train/  <id>.wav    5,604 files
    └── test/   <id>.wav    1,592 files
```

> Note the nested `audio/audio/` path. Audio for a row is `data/audio/audio/{train|test}/{id}.wav`.

### Fields

**`train.csv`**

| Column | Type | Meaning |
|---|---|---|
| `id` | string (8 hex chars, e.g. `581a44c1`) | Recording ID = WAV filename without `.wav` |
| `label` | string (`C01`–`C41`) | Category. **May be wrong if `checked = 0`** |
| `checked` | 0 / 1 | `1` means the label is verified correct. `0` means unverified and possibly wrong |

**`test.csv`**: one column, `id`.

**`sample_submission.csv`**: `id,label`. Every row is filled with the placeholder `C01 C02 C03`.

### Audio format
- Mono WAV, 16-bit PCM, **22,050 Hz** (the same for every file)
- Variable length:

| Split | Min | Median | Mean | Max | Total |
|---|---|---|---|---|---|
| Train | 0.38 s | 4.93 s | 7.88 s | 31.4 s | 12.3 h |
| Test  | 0.42 s | 3.79 s | 5.49 s | 30.9 s | 2.4 h |

Test clips are noticeably shorter on average than training clips. Keep this in mind for duration-dependent features.

### Label statistics (from our own inspection)
- **41 classes**, `C01`–`C41`. **Imbalanced**: 42 clips (C03) up to 242 (C21) per class.
- **620 verified** (`checked=1`) vs **4,984 unverified** (`checked=0`). Only about 11% of training labels are guaranteed correct.
- Verified counts per class: **34 classes have 10 verified clips**. **7 classes (C03, C05, C10, C14, C36, C38, C39) have 40 verified clips**. These 7 are mostly small classes that are almost fully verified (C03 has 40 of 42 clips verified).
  The data page says *"every category has the same number of checked recordings"*, but the actual file does not match that. It may be worth asking the TA about.

---

## 4. Submission format

CSV with a header, **one row per test id (1,592 rows)**:

```csv
id,label
c99ed9e0,C07 C12 C01
f7988da2,C21
af43e3af,C04 C33 C18
```

- `label` holds **1 to 3** codes separated by spaces, **ordered from most to least likely**.
- **Always submit 3 guesses.** Under MAP@3 an extra guess can only raise the score, never lower it.

---

## 5. Metric: MAP@3

Each test clip has exactly one true label, so the score for a single clip is:

| True label's position in your list | Score |
|---|---|
| 1st | 1.0 |
| 2nd | 0.5 |
| 3rd | 0.333 |
| not in top 3 | 0 |

The leaderboard score is the mean of this over all test clips. So we should rank classes by predicted probability (e.g. `predict_proba`) and submit the top 3.

```python
def map3(y_true, top3):          # top3: list of [c1, c2, c3]
    return np.mean([1/(p.index(t)+1) if t in p else 0 for t, p in zip(y_true, top3)])
```

**Leaderboard:** the public LB is scored on part of the test set and the **private LB on the rest**. The **final ranking uses the private LB**. Don't overfit to the public score. For validation, trust a **cross-validated MAP@3 computed on `checked=1` rows only**, since those are the only labels we know are correct.

---

## 6. Rules (summary)

**Allowed models** (from the course and Bishop's PRML):
- linear, ridge, lasso and Bayesian regression; logistic and softmax regression; GLMs
- LDA/QDA, naive Bayes, k-NN, KDE
- kernel methods, Gaussian processes, SVMs
- GMMs and EM, HMMs, k-means, PCA
- decision trees, random forests, bagging, stacking
- gradient boosting (XGBoost, LightGBM, CatBoost, sklearn HistGB)
- noisy-label methods built from these: sample weighting, cross-validated filtering or relabelling, EM over the true label, self-training, label propagation

**Allowed libraries:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `imbalanced-learn`, `xgboost`, `lightgbm`, `catboost`, `librosa`, `soundfile`, `joblib`, `matplotlib`, `seaborn`. Ask the TA before using anything else.

**Not allowed:**
- Any external data. Do not search for or download the original recordings or labels.
- Deep or sophisticated neural nets, and frameworks like PyTorch, TF, Keras or JAX.
- **Any pre-trained model or embedding** (VGGish, YAMNet, PANNs, OpenL3, CLAP, BEATs, AST, Whisper, wav2vec…).
- AutoML (auto-sklearn, TPOT, H2O…).
- Using LLMs or generative models to label clips or produce predictions. They are allowed for writing code and suggesting ideas.
- **Labelling by ear.** Listening is fine for understanding the data, but labels or correctness judgements you assign yourself cannot be used anywhere.
- Sharing code or predictions between teams.

---

## 7. Course requirements (from `Project-Instructions.pdf`)

1. The notebook is version-controlled on the **group representative's GitHub**, with the TA added as a collaborator.
2. **Every Kaggle submission gets a git tag** with a unique version number and the date, for example:
   ```bash
   git tag -a sub-v01-2026-11-24 -m "Kaggle sub #1: baseline MFCC + LogReg, public LB 0.xx"
   git push origin --tags
   ```
3. **Individual contributions must be visible as each member's own commits.** The whole team is penalised if they are missing.
4. The final deliverable is **one notebook** containing only:
   - code that produces the CSVs for the **three selected model versions**
   - an analysis of improvements over the baseline
   - markdown cells recording intermediate results
5. Grading has five parts with undisclosed weights:
   - leaderboard rank
   - gains across the 3 model versions
   - data and error analysis
   - individual contributions
   - each member's ability to explain all the work
6. Only the **last submission before the deadline** counts.

---

## 8. Suggested plan for 3 model versions

| Version | Idea |
|---|---|
| **v1: baseline** | Fixed-length features per clip: MFCC (+Δ, ΔΔ) mean/std, spectral centroid/bandwidth/rolloff/contrast, ZCR, RMS, chroma. Train logistic regression or an SVM on **`checked=1` rows only**. Submit the top 3 classes from `predict_proba`. |
| **v2: use noisy data** | Train on all rows with sample weights (e.g. verified = 1.0, unverified = w). Use gradient boosting or an SVM, plus richer features (log-mel band statistics, percentiles). Tune `w` by CV MAP@3 on verified rows. |
| **v3: clean the labels** | Use cross-validated predictions to **filter or relabel** unverified rows where the model confidently disagrees. Then self-train or pseudo-label (optionally on test). Finish with an ensemble or stack of LGBM + SVM + LogReg. |

Error analysis to include: a per-class confusion matrix on verified rows, MAP@3 by class and by clip duration, and examples where the model and the noisy label disagree.

> **Validation rule of thumb:** evaluate only on `checked=1` rows, using stratified K-fold. Unverified labels make the validation score unreliable.
