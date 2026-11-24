# Agent B: frame-level encodings (soft BoAW + GMM Fisher vectors) + clip stats -> weighted LogReg

## Idea
Clip summary stats throw away the distribution of frames. Each clip's per-frame descriptors are encoded against
unsupervised codebooks learned on the training frames (the classic pre-deep-learning audio event/scene recipe):
- Frame descriptor (72-d): 128 log-mel bands pooled to 32 and shown relative to the clip max (loudness norm),
  MFCC 1-19, c0 relative to the max, and dMFCC. Frames more than 60 dB below the clip max are dropped. Standardised.
- Soft bag-of-audio-words: MiniBatchKMeans with K=256 on 60k sampled frames. Each frame is softly assigned to its
  5 nearest codewords with Gaussian weights, then the histogram is averaged and square-rooted (Hellinger).
- Improved Fisher vector: PCA-whitened to 40-d, then a 64-component diagonal GMM. Mean and variance gradients
  (5,120-d), with signed-sqrt power norm and L2 norm.
- The 590 provided clip stats (log duration), standardised.
- The blocks are concatenated with per-block scales (BoW x2, FV x3, clip x0.15), which act as per-block
  regularisation. One multinomial LogisticRegression (C=1) is fit with sample weights verified=1.0, unverified=0.1.

## What I tried (3-fold CV MAP@3 on verified rows, codebooks fit once on all train frames)
| config | CV3 |
|---|---|
| clip stats only (scale 0.05) | 0.616 |
| BoAW only / FV only | 0.492 / 0.530 |
| BoAW + clip | 0.674 |
| all, scales 1/1/0.05, w_unver 0.3 | 0.695 |
| all, scales 1/1/0.15, w 0.3 | 0.736 |
| drop FV / drop BoAW | 0.728 / 0.732 (both blocks help) |
| BoW x2 / FV x2 / w 0.15 / w 0.5 | 0.743 / 0.747 / 0.748 / 0.731 |
| BoW x2, FV x2, w 0.15 | 0.760 |
| **BoW x2, FV x3, clip 0.15, w 0.1** | **0.7635** |
| BoW x3, FV x3, w 0.15 | 0.756 |
| clip 0.1, BoW x2, FV x2, w 0.15 | 0.751 |

A lower weight on unverified rows was consistently better.

## Final: honest kit.cv_eval, k=5 (codebooks refit inside fit for each fold)
**CV MAP@3 = 0.7726 +- 0.0378** (folds 0.747, 0.755, 0.801, 0.831, 0.729), against the EDA baseline of about 0.73.

## Runtime
On warm disk cache, fit+predict takes 61-75 s per fold with 2 threads (load ~10 s, k-means ~12 s, GMM ~18 s,
encoding ~50 s, LogReg ~15 s). One cold read of the 5.4k frame files took ~130 s on this machine (OneDrive I/O),
so the worst case is about 3.5 min, under the 5-min limit. BLAS is limited to 2 threads (threadpoolctl) and the
loader to 2 threads. Seed 0.

## Not tried (time)
OOF relabel/filter of unverified rows, multiple codebooks or segment classifiers, and GBDT on the encodings.

## Sources
- openXBOW: https://github.com/openXBOW/openXBOW , https://arxiv.org/abs/1605.06778
- Soft vs hard BoW assignment (Phan et al.): https://www.isip.uni-luebeck.de/fileadmin/files/publications/phan2015c.pdf
- GMM supervectors for ASC: https://www.isca-archive.org/interspeech_2017/hyder17_interspeech.html , https://arxiv.org/pdf/1607.06706
- Improved Fisher vector (Sanchez, Perronnin et al., IJCV 2013): https://pure.uva.nl/ws/files/19494509/SanchezIJCV2013.pdf
- FSDKaggle2018 task: https://arxiv.org/abs/1807.09902 ; DCASE2019 T2 noisy labels: https://arxiv.org/pdf/1906.02975
