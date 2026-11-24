# EDA — train sandbox (5,418 clips; secret holdout and test set excluded)

## 1. Labels

- 5418 clips, 434 verified (8.0%), 41 classes.
- Clips/class: min 30 (C03), median 149, max 239 (C21). Imbalance ratio 8.0x.
- Verified/class: 34 classes have 7 verified clips, 7 classes have 28. Classes with many verified: ['C03', 'C05', 'C10', 'C14', 'C36', 'C38', 'C39'] — these are small classes that are almost fully verified.

## 2. Audio properties

- Duration: min 0.38s, median 4.97s, mean 7.95s, max 31.44s. <1s: 8.4%, >10s: 29.8%, >=29.9s: 0.3%.
- Median duration per class ranges from 1.3s (C09) to 16.6s (C35) -> duration is itself a discriminative feature.
- Verified vs unverified median duration: 3.64s vs 5.18s.
- Clipping: 0.2% of clips have >0.1% samples at |x|>0.99. Peak amplitude median 0.61, 3.1% very quiet clips (peak<0.05) -> per-clip loudness normalisation matters.

## 3. Duplicates

- Exact audio duplicates: 0 groups, 0 clips.
- Near-duplicate pairs (cosine>0.995 on standardised features): 0, of which 0 have different labels.

## 4. Feature space

- 590 clip-level features; PCA: 10 comps explain 55.0%, 50 explain 77.7%.

## 5. Baselines and label-noise estimate

- LogReg on clip stats, 5-fold CV MAP@3 on verified rows — **ver_only**: 0.6927 ± 0.0295
- LogReg on clip stats, 5-fold CV MAP@3 on verified rows — **all_equal**: 0.6985 ± 0.0401
- LogReg on clip stats, 5-fold CV MAP@3 on verified rows — **all_w**: 0.7311 ± 0.0290
- Verified-only model: OOF top-1 acc on verified = 0.604. On unverified rows it agrees with the given label 0.303 (top-1) / 0.544 (top-3).
- **Rough noise-rate estimate** = 1 - agree/acc ≈ **50%** of unverified labels are wrong (assumes errors are class-independent; treat as ballpark).
- Confident-learning style: 4.2% of unverified clips are *confidently* mislabelled (OOF prob of given label <0.05 while another class >0.5).
- Per-class agreement (verified-model vs given label) — lowest: C24 0.04, C04 0.05, C26 0.09, C34 0.09, C08 0.12, C35 0.13; highest: C21 0.69, C10 0.71, C38 0.72, C15 0.84, C03 1.00.
- Top (given -> model-predicted) pairs among suspects: C12->C07 (5), C17->C37 (4), C37->C17 (4), C13->C04 (3), C37->C21 (3), C25->C37 (3), C23->C27 (3), C18->C09 (3), C26->C11 (2), C35->C15 (2).
- Suspects' predicted classes spread over 35 classes (max share 8.2%) -> noise is mostly diffuse (many target classes), with a few confusable pairs (C17<->C37, C12->C07).
- Agreement by duration bin: (0, 1]: 0.32, (1, 2]: 0.34, (2, 4]: 0.35, (4, 8]: 0.27, (8, 16]: 0.28, (16, 40]: 0.26.

## 6. Takeaways for modelling

- Validation must use **verified rows only**; unverified labels can't be trusted as ground truth.
- Noisy rows still carry signal — compare `ver_only` vs `all_equal` vs `all_w` above to see whether they help and how much down-weighting matters.
- Strong class imbalance + very different durations -> consider class weights / duration-aware features, and frame/segment-level modelling for long clips.
- A large fraction of unverified labels look wrong -> label cleaning (filter/relabel/EM over true label/self-training) is a key lever.
- Some classes are almost fully verified (small classes) — these are reliable anchors.

Figures: `eda/figs/class_counts.png`, `eda/figs/duration_by_class.png`, `eda/figs/pca.png`. OOF table: `eda/unverified_oof.csv`.
