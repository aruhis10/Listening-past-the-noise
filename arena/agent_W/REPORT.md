# Agent W: window-level modelling

## Final model (`solution.py`, features in `wfeat.py`)
- **Windows:** each clip's frame array is cut into 130-frame (~3 s) windows with 50% overlap. A clip shorter than one window gives one window. On average about 6 windows per clip.
- **Per-window features (360-d):**
  - log-mel loudness-normalised to the clip max (floored at -80 dB) and pooled to 32 bands: mean / std / max, plus the mean relative to the window max
  - MFCC mean / std, |dMFCC| mean, dMFCC std, ddMFCC std
  - 2-D DCT of the log-mel patch (resampled to 16 time steps x 32 bands), low-order 6x10 coefficients
  - energy and spectral-flux stats, plus log #frames
  - clip context appended to every window: log duration, clip 32-band mean and std
- **Window models:** each window inherits its clip's label and weight (verified 1, unverified 0.05). Both are multinomial LogReg with C=0.05:
  - `wplain` uses the window features only.
  - `wctx` appends agent D's standardised 913-d clip vector to every window, giving a hybrid local + global descriptor.
  - Clip probability is the arithmetic mean of the window probabilities.
- **Clip models:** agent D's code, copied: the 913-d features with LogReg (C=0.05, unverified w=0.05), and shrinkage-LDA fitted on all rows -> cosine kNN (k=100, w=0.03).
- **Blend:** 1.5*D_lr + 1.0*D_knn + 1.0*wctx + 0.5*wplain, renormalised. The weights come from a grid search on OOF matrices computed on kit's 5 folds.
- **Column order:** the `clip_features.csv` columns are pinned at fit and re-selected with `.loc[ids, cols]` at predict. The window feature layout is fixed by code, and its dimension is asserted at predict.

## Results (kit folds, 5-fold OOF on verified rows; pairs are plain / prior-corrected MAP@3)
| model | OOF | prior-corr |
|---|---|---|
| D clip LR (reproduced) | 0.7849 | 0.8311 |
| D clip LDA->kNN | 0.7730 | 0.7824 |
| **D blend (reference)** | **0.8022** | **0.8285** |
| window 1.5 s, LR w=.05 C=.05 (mean log-probs / mean probs) | 0.697 / 0.697 | 0.699 / 0.697 |
| window 1.5 s, LDA->kNN on windows | 0.613-0.625 | 0.60-0.61 |
| window 1.5 s, LR, per-clip weighting (w / #win), w=.1 C=.1 | 0.717 | 0.783 |
| window 3 s, LR (`wplain`) | 0.715 | 0.734 |
| window 3 s, LR, per-clip weighting, w=.1 C=.1 | 0.724 | 0.788 |
| window 3 s, MIL re-weighting (2nd fit, window weight x p(label)/clip-mean), 3 folds | ~0.73 (no gain) | - |
| window 3 s + D clip context, LR (`wctx`) | 0.741 | 0.794 |
| window 3 s + D clip context, LDA->kNN | 0.734 | 0.754 |
| window 3 s + ctx + per-clip weighting, w=.1 C=.1 (3 folds) | LR worse (0.69 on folds 0-1); kNN about the same | - |
| blend D_lr, D_knn, w1.5s-LR, w1.5s-kNN (2, 1.5, .5, 1) | 0.8107 | 0.8288 |
| blend D_lr, D_knn, wctx (2, 1, 1.5) | 0.8007 | 0.8408 |
| **blend D_lr, D_knn, wctx, wplain (1.5, 1, 1, .5)**, offline | **0.8057** | **0.8389** |

**Final kit.oof_eval (name W): OOF MAP@3 = 0.8038, prior-corrected = 0.8330** (D reference on the same folds: 0.8022 / 0.8285, so +0.0016 / +0.0045). The offline blend gave 0.8057 / 0.8389; the gap is probably from the clip-context scaler being fitted on train rows only in the real solution (the offline harness standardised over all clips), plus noise.
Per fold: 0.7874 / 0.8142 / 0.8448 / 0.8295 / 0.7422.

**Runtime:**
- Fold 0 took 177 s for fit+predict on 2 threads.
- The later folds took 350-560 s, because the machine was at 100% CPU from other agents and my process got about 0.7 of a core.
- On 2 free cores the budget is about 3 min: window features take about 40 s, the two window LogRegs about 60 s each, and D's models about 40 s.
- If the referee machine is loaded, setting `max_iter` of the window LRs to 150 roughly halves their cost.

## Findings
1. On their own, window models are clearly weaker than clip models: about 0.70-0.74, against 0.785 for D's LR. Inherited clip labels make windows noisy, because many windows do not contain the event, and kNN on windows suffers most (0.61). Longer windows (3 s) beat 1.5 s.
2. Mean-of-log-probs and mean-of-probs aggregation are within noise of each other.
3. Dividing window weights by #windows per clip strongly raises the prior-corrected score (+0.05 to +0.08), because long clips (mostly big classes) stop dominating. It did not combine well with the clip-context features at w=.1, C=.1.
4. Appending the clip vector to each window (`wctx`) is the best window model. In the blend with D it adds +0.0035 plain and +0.010 prior-corrected, offline.
5. **0.86 was not reached.** Window modelling is a modest diversity source, not the big lever hoped for.

## Not done (time)
- 1 s windows: a cache was built (`cache/win43.npz`) but not evaluated.
- Per-clip weighting tuned jointly with `wctx`.
- Stats of the window posteriors as clip features for a stacker.
- Top-k window pooling.

## Sources
- Segment-wise vs clip-wise SED, max/mean pooling of segment probabilities: https://arxiv.org/pdf/2101.07687v1.pdf
- Adaptive (auto-)pooling for weakly labelled SED; mean pooling assumes the event fills most of the window: https://arxiv.org/pdf/1804.10070.pdf
- Majority vote vs supervector aggregation of frame classifiers for ASC: https://ira.lib.polyu.edu.hk/bitstream/10397/88459/2/Jiang_Comparison_Supervector_Majority.pdf
- DCASE2016 ASC/SED frame classifiers + aggregation: https://arxiv.org/pdf/1607.06706
- Folded mean aggregation of window probabilities: https://www.arxiv.org/pdf/1607.02383
- Spectro-temporal modulation features (motivation for the 2-D DCT of log-mel patches): https://arxiv.org/pdf/2505.23509
- FSDKaggle2018 task: https://arxiv.org/abs/1807.09902

Files: `solution.py`, `wfeat.py`, `exp.py` (cached-window CV harness on kit's folds), `d_oof.py` (D OOF on the same folds), `blend.py`, `build_cache.py`, `log_*.txt`, `oofx/`.
