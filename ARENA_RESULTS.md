# Arena results: what we tried, what helped, what hurt

**Setup.**
- **Secret holdout:** 186 verified train clips, never seen by any agent.
- **Agents' training data:** a sandbox of the other 5,418 train clips. The test set was not touched during model selection.
- **Offline metrics:** out-of-fold (OOF) MAP@3 on the 434 verified sandbox clips over 5 fixed folds, reported two ways:
  - **plain**
  - **prior-corrected**: each eval clip is reweighted to the class mix of the full train set. Verified rows over-represent 7 small classes.
- **Calibration against Kaggle:** the public leaderboard (LB) lands between the two offline metrics. v02: OOF 0.806 plain / 0.867 prior, LB 0.848. So we choose models on the **average of the two**.

## Leaderboard submissions
| Ver | Model | OOF plain | OOF prior | Holdout | Public LB |
|---|---|---|---|---|---|
| v01 | D + B (equal, prob avg) | — | — | 0.831 | **0.8425** |
| v02 | D .31 + B .47 + A .22 (log blend) | 0.806 | 0.867 | 0.827 | **0.8477** |
| v03 | B .33 + A .11 + F .56 (log blend) | 0.818 | 0.865 | 0.832 | *pending* |

## Individual models (same folds)
| Agent | Idea | OOF plain | OOF prior | Holdout |
|---|---|---|---|---|
| baseline | LogReg on 590 clip stats, unverified w=0.3 | 0.731 (CV) | — | 0.752 |
| C | baseline + class-balanced weights + soft bootstrapping | 0.771 (CV) | — | 0.769 |
| A | + ~345 frame features, LogReg 0.7 + LightGBM 0.3 | 0.767 | 0.846 | 0.771 |
| B | soft bag-of-audio-words (K=256) + Fisher vectors (GMM-64) + clip stats → LogReg | 0.773 | 0.844 | 0.807 |
| D | clip stats + loudness-normalised frame stats; LogReg + LDA(all rows)→cosine kNN | 0.802 | 0.829 | 0.812 |
| W | D + 3 s window-level LogRegs (mean of window probs) | 0.804 | 0.833 | — |
| S | B's richer encodings + D's models + transductive self-training | 0.811 | 0.847 | — |
| **F** | **D + modulation spectrum, 2-D DCT, MFCC 21–40, attack/decay/onset, mel-HPSS** | **0.814** | 0.847 | **0.846** |

## What helped
1. **Loudness-normalised frame-level log-mel statistics** (D, A): +0.03.
2. **Very low weight on unverified rows** (0.03–0.1) once the features are strong (D, B): +0.02–0.04. About 50% of unverified labels are wrong (EDA).
3. **LDA fitted on all rows → cosine kNN**, averaged with LogReg (D): +0.015–0.02. A denoised metric space.
4. **Spectro-temporal features**: modulation spectrum, 2-D DCT, higher MFCCs, attack/onset (F): +0.012 / +0.018.
5. **Blending different representations** (stat-based D/F with encoding-based B): +0.01–0.02.
6. Class-balanced weighting (C): +0.03 on CV, but much of it is a prior-shift artefact of the eval rows.

## What hurt or did nothing
- **Any label "cleaning" driven by the model itself:**
  - hard filtering / relabelling: −0.03 to −0.15
  - EM noise model
  - confident-learning reweighting
  - agreement-based reweighting even with the stronger F model: −0.02

  The base models are only about 70–78% top-1, so "suspect" rows are mostly hard but correct.
- Unverified weight ≥ 0.3; LDA fitted on verified rows only; whitened PCA; RBF-SVM; big GBDTs (slow, below LogReg).
- **Window-level models alone** (0.70–0.74): windows inherit noisy clip labels. They help only slightly in a blend.
- Transductive self-training: +0.001–0.002, within noise.
- Per-block feature scaling on top of D/F features.

## Takeaway
Every classical approach converges to about 0.81 plain / 0.85–0.87 prior offline, about 0.85 LB. The remaining gains come from better *representations* (F's spectro-temporal features were the only Round-2 component with a clear gain), not from noise handling.

## Suggested 3-version story for the final notebook
1. **Baseline:** LogReg on clip stats (holdout 0.752).
2. **Improved:** D, i.e. frame features + low noisy weight + LDA-kNN ensemble (holdout 0.812, LB about 0.84 as part of v01).
3. **Best:** v03 blend, B + A + F.
