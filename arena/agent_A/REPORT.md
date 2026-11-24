# Agent A: handcrafted frame features + LogReg/LightGBM blend

## Idea
Add about 345 descriptors computed from the per-frame arrays (`feat_dir/frames/<id>.npy`) to the 590 precomputed clip statistics, then train a linear model and a GBDT and blend them.
Rows with unverified labels are kept but down-weighted (w=0.3). The GBDT also uses soft class balancing.

New frame features (`feats.py`):
- **Energy envelope** (from the summed mel power): percentiles relative to the clip maximum, std, skew and kurtosis. Also the fraction of active frames at -10, -20 and -30 dB, active duration, number of active segments and segment rate (an onset proxy), envelope-derivative stats, and the time and position of the peak.
- **Spectral flux**: mean, std, p90 and max.
- **Clip-normalised log-mel at 32 bands**: mean, std, p10, p90, skew and kurtosis per band, plus the mean spectrum of the active frames with its level removed (spectral shape).
- **Mel-centroid trajectory, spectral entropy and flatness**, measured over the active frames.
- **MFCCs**: mean and std over active frames, skew and kurtosis of MFCC 0..12, and the mean of MFCC 0..5 in each third of the clip (beginning, middle, end).
- **Periodicity**: envelope autocorrelation (maximum, lag of the maximum, and mean).

## Model (`solution.py`)
- StandardScaler + multinomial LogisticRegression (C=0.05). Sample weight is 1.0 for verified rows and 0.3 for unverified rows.
- LightGBM: 150 trees, learning rate 0.1, 7 leaves, colsample 0.2, max_bin 63, n_jobs=2. It uses the same weights times (mean class weight / class weight)^0.5.
  - A time-guard callback stops adding trees once fit() has run for 200 s, so fit plus predict stays under 5 minutes on a loaded machine.
- Final prediction is 0.7 × LogReg + 0.3 × LightGBM.
- Feature rows are cached per absolute feat_dir in `_cache/`. The cache for the sandbox is already filled. A new feat_dir is featurised when it is first used, at about 20–35 ms per clip with 2 jobs.

## Results (honest kit CV, MAP@3 on held-out verified rows)
| Setup | CV |
|---|---|
| LogReg, 590 clip feats, w_unv=0.3 (k=3) | 0.722 |
| LogReg, clip + frame feats (935), w_unv=0.3 (k=3) | 0.739 |
| LightGBM alone, all feats (fold 0 of k=3) | 0.723 (LogReg on the same fold: 0.738) |
| Blend 0.7 LR / 0.3 GBM (fold 0 of k=3) | 0.748 (0.5/0.5: 0.746, 0.3/0.7: 0.737) |
| **Final, kit.cv_eval k=5** | **0.7672 ± 0.0240** (folds 0.768 / 0.763 / 0.791 / 0.789 / 0.725) |

(The EDA baseline was LogReg on clip stats with w=0.3, at 0.731 for k=5.)

## Runtime
- Measured with cached sandbox features on a shared, heavily loaded 8-core machine: fit + predict took 89–203 s per fold.
- Featurising the full sandbox from scratch takes about 2 min with 2 jobs. Beyond that, the GBM time guard caps fit at about 200 s.

## Not done (time)
- I did not tune the class-balance power, w_unv or C beyond the values above.
- I did not try confident-learning filtering of unverified rows.
- Large GBMs are expensive: 41 classes × trees with 2 threads took more than 10 min per 3-fold run here. That is why the GBM is kept shallow and short.

## Sources
- DCASE2018 Task 2 / Freesound General-Purpose Audio Tagging: statistical features + GBM stacking. https://arxiv.org/pdf/1807.09902 and https://ar5iv.arxiv.org/html/1810.12832
- FSDnoisy18k, learning with noisy web-audio labels. https://arxiv.org/pdf/1901.01189
- Freesound Audio Tagging 2019 (noisy + curated), DCASE 2019 Task 2. https://arxiv.org/pdf/1906.02975 ; 6th-place noisy-label filtering write-up: https://medium.com/@mnpinto/multi-label-audio-classification-7th-place-public-lb-solution-for-freesound-audio-tagging-2019-a7ccc0e0a02f
- LightGBM on handcrafted audio features fused with a CNN for acoustic scenes: https://arxiv.org/pdf/1806.07506
- Confident learning (label-noise pruning): https://arxiv.org/pdf/1911.00068
