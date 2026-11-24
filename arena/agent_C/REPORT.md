# Agent C: noisy-label learning

## Idea
Use a strong, cheap linear base model (standardised 590 clip features with log-duration, multinomial LogReg, C=0.05). Spend the effort on how the noisy rows are weighted and relabelled:
1. Verified rows get weight 1 and unverified rows weight 0.3.
2. **Class-balanced reweighting:** each row is multiplied by `mean_count / weighted_count[class]`.
3. **Soft bootstrapping (Reed et al.):** 4-fold OOF LogReg probabilities are computed on all training rows. Each unverified row's target becomes `0.6*onehot(given) + 0.4*p_oof`, and verified rows keep their hard label. The final LogReg is trained on these soft targets by expanding each row into its top 4 classes, with each copy weighted by its target probability.

Everything is recomputed inside `fit()`. Features are read from the `feat_dir` the caller passes in.

## What I tried (honest CV on verified rows; "k3" = own harness with the same folds as kit, 3 folds)
| Variant | CV MAP@3 |
|---|---|
| LogReg, unverified w=0.3 (k5) | 0.7296 (C=0.05), 0.7253 (C=0.02) |
| PCA(200, whitened) + LogReg | 0.672 (worse) |
| Ridge one-vs-all regression on one-hot targets, w=0.05 / 0.2 / 0.5 (k5) | 0.720 / 0.665 / 0.606 |
| Ridge + EM posterior over true label (diagonal noise matrix, a=0.3-0.5) | 0.54-0.65 (worse) |
| Ridge + confident-learning filtering (drop or down-weight unverified rows whose given label is not in OOF top-k) | 0.61-0.69 (worse than no filtering) |
| LogReg w=0.3 (k3) | 0.7208 |
| + class-balanced weights, power 0.5 / 0.75 / **1.0** / 1.5 | 0.7374 / 0.7477 / **0.7527** / 0.7562 |
| LogReg w=0.3, soft bootstrap beta=0.6 (no class balance, k3) | 0.7266 (+0.006) |
| soft bootstrap beta=0.4, w2=0.5 | 0.7181 |
| EM posterior with LogReg OOF, a=0.5 / a=0.3,w2=0.5 | 0.7223 / 0.7154 |

Findings:
- Removing or relabelling "suspect" unverified rows consistently hurt. The base model is weak (about 60% top-1), so many rows it disagrees with are hard but correctly labelled examples. Hard filtering throws that signal away.
- The noise is mostly diffuse, so a low, uniform down-weighting already captures most of the benefit.
- The largest single gain came from class balancing. Part of it is probably a prior shift: the verified evaluation rows over-represent 7 small classes. I kept power 1.0 (plain balancing) rather than the slightly better 1.5 to avoid overfitting that prior.
- Soft bootstrapping gives a small gain, and I kept it in the final model.

## Final
- Config: class-balanced weights, unverified w=0.3, soft bootstrap beta=0.6, LogReg C=0.05.
- Final CV MAP@3 (kit, k=5): **0.7706 +- 0.0321** (folds 0.745, 0.770, 0.814, 0.797, 0.727). Baseline LogReg w=0.3 on the same kit folds: 0.7296.
- Runtime: fit+predict 77-110 s per fold with 2 threads (5 LogReg fits: 4 OOF + 1 final), well under the 5-min limit.

## Sources
- Northcutt, Jiang, Chuang, *Confident Learning: Estimating Uncertainty in Dataset Labels*: https://arxiv.org/abs/1911.00068
- Hendrycks et al., *Using Trusted Data to Train Deep Networks on Labels Corrupted by Severe Noise* (Gold Loss Correction, noise matrix estimated from trusted data): https://arxiv.org/pdf/1802.05300
- Reed et al., *Training Deep Neural Networks on Noisy Labels with Bootstrapping*: https://arxiv.org/abs/1412.6596
- Fonseca et al., *Learning Sound Event Classifiers from Web Audio with Noisy Labels* (FSDnoisy18k): https://arxiv.org/abs/1901.01189
- Freesound Audio Tagging 2019 solutions (Akiyama and Sato, Ebbers and Haeb-Umbach): https://archive.nyu.edu/jspui/bitstream/2451/60774/1/DCASE2019Workshop_Akiyama_63.pdf, https://archive.nyu.edu/jspui/bitstream/2451/60729/1/DCASE2019Workshop_Ebbers_54.pdf
