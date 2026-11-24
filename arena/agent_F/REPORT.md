# Agent F (Round 2): richer features + agreement reweighting on agent D's LR + LDA-kNN

## Final model (`solution.py`, features in `feats.py`)
- **Features (1,256 dims):** agent D's 913 (590 clip stats with log-duration, plus 323 loudness-normalised 64-band log-mel stats). Added four new blocks, all computed from `feat_dir/frames/<id>.npy` and cached per file, keyed by its absolute path (`_cache/`):
  - **MOD (160):** the modulation spectrum. For 16 band envelopes, I took the Hann-windowed FFT over time and kept the log relative power in 6 modulation bands (0.5-1, 1-2, 2-4, 4-8, 8-16 and 16-21.5 Hz), plus log total modulation energy per band. I also added a 2-D DCT of a 32x32 resampled log-mel patch, keeping the first 6x8 coefficients.
  - **MF40 (100):** MFCC 21-40, the DCT of the 128-band normalised log-mel. Stats: mean and std, std of delta for all 40 coefficients, and mean |delta| for coefficients 1-20.
  - **TEMP (20):** temporal centroid; attack time (peak and -20 dB variants); decay time and decay slope; onset rate from spectral-flux peaks; flux stats; envelope periodicity (autocorrelation max and its lag); number of events; spectral peakiness and flatness on active frames; dominant-band position and its jitter.
  - **HP (13):** a Fitzgerald median-filter HPSS on linear mel power (17-frame and 17-band median filters, soft masks). Gives the energy-weighted harmonic ratio and its spread, harmonic/percussive log-ratio in 4 frequency bands, and spectral-peak counts. A full-STFT librosa HPSS cost 1.4 s per clip, so I dropped it.
  - All blocks are StandardScaled and clipped to +-6. Clip-feature column order is pinned at fit (`F[cols]`), and ids are read as strings.
- **Models (same as agent D):** multinomial LogReg (C=0.05, unverified w=0.05), plus shrinkage-LDA (0.3, 40 dims) fitted on all rows, then cosine kNN (k=100, T=0.1, unverified w=0.03). The two are combined by a 50/50 mean.

## Tries (`exp.py`: same 5 folds as `kit.oof_eval`; cells are OOF MAP@3 / prior-corrected)
| Variant | LR | kNN | LR+kNN |
|---|---|---|---|
| Agent D reproduction (CLIP+D) | .786 / .832 | .773 / .782 | **.802 / .828** |
| + MOD + MF40 + TEMP + HP | .785 / .844 | .785 / .798 | **.814 / .847** |
| same, per-block sqrt(323/dim) scaling | .787 / .837 | .791 / .805 | .806 / .834 (worse) |
| Agreement reweighting: stage-1 4-fold OOF LR; unverified w=0.3 if the given label is OOF top-1 with p>0.2, else 0.02 | .767 / .834 | .785 / .798 | .795 / .829 (worse, 3.5x slower) |
| C=0.1; kNN k in {60,100,200} x T in {0.05,0.1} | .785 / .840 | best .795 / .816 (k200, T.05) | best .813 / .847 (k100, T.1), no gain over C=0.05 |

Findings:
- The new blocks raise the blend by +.012 / +.018, and both numbers improve. kNN gains the most, so the LDA space gets better.
- Agreement reweighting hurts, consistent with the Round-1 results for hard filtering and EM relabelling. Up-weighting the rows the model already agrees with adds easy, redundant examples. Down-weighting the rest removes hard but correct ones.
- Because of the time limit, I stopped two more agreement variants partway: top-2 with t=0.1 and kNN weights, and top-1 with t=0.3, w_hi=0.6. Soft targets and per-block leave-one-out ablation were not run.

## Final kit run (`kit.py solution.py F`)
Folds 0.8027 / 0.7931 / 0.8448 / 0.8257 / 0.8043. **OOF MAP@3 = 0.8141, prior-corrected = 0.8465.** OOF probs are saved to `arena/oof/F.npy`.

## Runtime
- Fit+predict per fold: 31-151 s with a warm cache. Fold 0 took 569 s because it read about 5.4k cache files from OneDrive cold on a heavily loaded machine.
- Cold feature extraction is about 0.1-0.2 s per clip with 2 jobs. The full sandbox took 497 s and was precomputed. About 1,600 query clips take roughly 150 s.

## Sources
- Chang et al., Spectrotemporal Modulation features (Interspeech 2025): https://arxiv.org/abs/2505.23509
- Chakrabarty et al., spectro-temporal modulation for scene classification: https://engineering.jhu.edu/lcap/data/uploads/pdfs/waspaa2015_chakrabarty.pdf
- 2-D DCT over log-mel: https://arxiv.org/pdf/2005.12779
- Fitzgerald, HPSS by median filtering: https://arrow.dit.ie/argart/9
- Trusted-set reweighting: https://arxiv.org/pdf/1910.00701 ; https://www.arxiv.org/pdf/2510.12209
- DCASE2018 T2 weighting and self-verification: https://personalpages.surrey.ac.uk/w.wang/papers/IqbalKPW_DCASE_2018.pdf ; https://www.cp.jku.at/people/dorfer/talks/dorfer_task2.pdf ; https://arxiv.org/pdf/1810.12832
