# Listening Past the Noise (ML Course Project – P4)

Kaggle competition: `project4` — audio classification (41 classes) with noisy / partially verified labels. Metric: **MAP@3**.

## Team
| Member | GitHub | Role |
|---|---|---|
| Aruhi (representative) | @aruhis10 | TBD |
| TBD | TBD | TBD |
| TBD | TBD | TBD |

TA: Parth (`krinew`)

## Rules summary
- Classical ML only (no neural nets / DL frameworks / pretrained embeddings / AutoML / external data).
- Allowed libs: numpy, pandas, scipy, scikit-learn, statsmodels, imbalanced-learn, xgboost, lightgbm, catboost, librosa, soundfile, joblib, matplotlib, seaborn.

## Layout
```
notebooks/     final + exploratory notebooks
src/           feature extraction & model code
submissions/   submitted CSVs (one per Kaggle submission)
SUBMISSIONS.md log of every Kaggle submission (tag, date, author, model, LB score)
data/          (gitignored) competition data – download with Kaggle CLI
```

## Setup
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
kaggle competitions download project4 -p data   # then unzip
```

## Submission versioning
Every Kaggle submission gets a git tag `sub-NN-YYYY-MM-DD` on the commit containing the notebook/code that produced it, plus a row in `SUBMISSIONS.md`.
