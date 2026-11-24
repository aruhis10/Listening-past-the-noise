# Agent D — kernel & metric methods + ensembling

## Final model (`solution.py`)
- **Features (913 dims):** 590 precomputed clip stats (duration -> log) + 323 frame-derived features computed at call time from `feat_dir/frames/<id>.npy`: loudness-normalised (minus clip max) 64-band log-mel mean / std / mean over loudest-50% frames / p95 / mean |delta|, plus energy std, fraction of frames within 20 dB of the peak, log #frames. StandardScaler, clipped to ±6.
- **Model 1:** multinomial logistic regression, C=0.05, sample weights verified=1, unverified=**0.05**.
- **Model 2:** shrinkage-LDA (eigen, shrinkage 0.3, 40 comps) fitted on all training rows -> L2-normalised discriminant space -> **cosine-similarity kNN** (k=100, vote weight = w_row * exp(cos/0.1), unverified w=**0.03**).
- **Ensemble:** arithmetic mean of the two probability matrices.

**Final CV MAP@3 (kit.cv_eval, k=5): 0.8022 ± 0.0173** (folds 0.805 / 0.799 / 0.814 / 0.822 / 0.771).
**Runtime:** 100–166 s per fold for fit+predict (≈ 40 s of it is frame-feature extraction), on a shared, busy machine; single-threaded sklearn (≤ 2 threads).

## What I tried (3-fold CV on verified rows, same honest protocol as kit; seed 0)
| Model | CV MAP@3 |
|---|---|
| LogReg, clip stats, std, C=0.05, w=0.2 | 0.732 |
| LogReg, clip stats, w=0.4 / quantile-transform w=0.2 | 0.717 / 0.724 |
| RBF-SVC (prob=True) on 590 std feats, C=1, w=0.3 | 0.677 (and ~135 s per fit, too slow) |
| LDA fitted on verified rows only -> kNN / LDA proba | 0.68–0.70 / 0.62–0.65 (too few rows) |
| LDA fitted on all rows -> LDA proba | 0.715 |
| LDA(all rows) -> cosine kNN k=30, w=0.3 | 0.720 |
| LDA(40d) -> RBF-SVC prob, C=0.3/1/3, w=0.3 | 0.732 / **0.737** / 0.729 |
| Confident-learning reweighting (OOF p(given label) scales unverified weight), LR w=0.4 | 0.725 (vs 0.717 without; less than simply lowering w) |
| **+ frame features:** LogReg w=0.2 / 0.1 / 0.05 / 0.02 | 0.750 / 0.762 / **0.769** / 0.768 |
| + frame feats: LogReg w=0.05, C=0.1 | 0.772 |
| + frame feats: LDA->kNN k=30 w=0.3 / 0.1 / 0.03 | 0.719 / 0.744 / 0.748 |
| + frame feats: LDA->kNN w=0.03, k=60 / 100; w=0.01 k=100 | 0.754 / **0.757** / 0.752 |
| + frame feats: LDA fitted with verified rows duplicated ×5 -> kNN | 0.750 |
| + frame feats: LDA->SVC w=0.1 / w=0.03 | 0.728 / 0.696 |
| Ensembles: LR(w.05)+kNN(k100) mean | **0.784** (geo-mean 0.785) |
| LR(w.05,C.1)+kNN(k100) | 0.790 (within noise; kept C=0.05) |
| 3-way adds (LDA-SVC, LDA proba, 2nd kNN) | no gain (0.75–0.78) |

Key findings: (1) the noisy rows matter, but with a **very small weight** (0.03–0.05); the larger weights of the EDA baseline (0.3) are too high once the features are strong. (2) Loudness-normalised frame log-mel stats added about +0.03. (3) LDA must be fitted on all rows: with ~350 verified rows it overfits. Fitted on all rows it gives a denoised 40-d metric space where a weighted cosine kNN is robust and complements the LR. (4) The RBF-SVM gave no gain on top of LR + kNN and Platt scaling is slow, so I left it out.

## Research sources
- Fonseca et al., DCASE2018 Task 2 / FSDKaggle2018 (noisy-label setting, 41 classes, MAP@3 baseline 0.694): https://arxiv.org/abs/1807.09902
- Kumar & Raj, Features and Kernels for Audio Event Recognition (χ²/RBF kernels on audio features): https://arxiv.org/pdf/1607.05765
- Cannings, Fan, Samworth, Classification with imperfect training labels (kNN/SVM are robust to label noise; LDA generally is not): https://arxiv.org/abs/1805.11505
- Gao, Yang, Zhou, On the Resistance of Nearest Neighbor to Random Noisy Labels: https://arxiv.org/pdf/1607.07526
- Di Salvo et al., embedding + filtered LDA + weighted kNN for noisy labels: https://arxiv.org/html/2408.14358v3
- scikit-learn SVC (Platt scaling with internal 5-fold CV, so probability=True is slow): https://scikit-learn.org/1.4/modules/generated/sklearn.calibration.CalibratedClassifierCV.html
- Signed-sqrt / Hellinger normalisation for audio (considered, not tested for lack of time): https://staff.aist.go.jp/takumi.kobayashi/publication/2014/ICASSP2014.pdf

Experiment code: `exp.py` (CV harness and model zoo), `ens.py` (ensemble search over cached fold predictions).
