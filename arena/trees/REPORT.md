# Tree-ensemble recipe (correlation-derived features + LightGBM/ExtraTrees + EM)

This recipe comes from another group. We tested it on 26 Nov with the standard kit folds: 434 verified sandbox clips, scored out-of-fold. MAP@3 is reported as plain / prior-corrected.

## Setup
- **Features:** 1,295 per clip. These are F's blocks (CLIP, D, MOD, MF40, TEMP, HP), plus PCEN band statistics, the HIT block and raw-audio properties (`features.py`).
- **Selection (`corrsel.py`):** refit inside each fold. It ranks features by ANOVA-F, drops near-duplicates at |r| > 0.95, adds derived contrasts z_i − sign(r)·z_j for pairs with 0.6 < |r| ≤ 0.95, and keeps the top 300. Only 1–4 derived features made it into the top 300.

## Results

| Model | OOF plain / prior-corrected |
|---|---|
| ExtraTrees, flat weights (unverified 0.05) | 0.710 / 0.812 |
| ExtraTrees, EM weights | 0.662 / 0.815 |
| ExtraTrees, EM weights, balanced | 0.731 / 0.824 |
| LightGBM, EM weights, 700 rounds | 0.757 / **0.853** |
| LightGBM, flat weights, 400 rounds | **0.760** / 0.834 |
| Average of ExtraTrees (balanced) + LightGBM (EM) | 0.756 / 0.847 |
| Reference: F (LogReg + LDA-kNN) | 0.814 / 0.847 |
| Reference: v03 | 0.817 / 0.864 |

Pairing the trees with F (weight 0.1–0.3) lowers plain by 0.001–0.007 and trainmix by up to 0.011 against v03. Everything fails the gate.

## Why it did not transfer
1. **The EM label weights were mis-specified.** The model assumed a wrong label is spread uniformly over the other 40 classes. Under that assumption EM concluded only 7% of labels are wrong. The EDA estimate is about 50%, so EM up-weighted the noise (ET_em < ET_flat).
2. **Trees fit the class mix of the noisy rows.** The large gap between plain and prior-corrected scores (0.76 vs 0.85) shows the trees learn the class mix of the noisy rows. LogReg + LDA-kNN on standardized features is about 0.05 better on plain MAP@3 with 434 clean rows.
3. **EM class-prior correction at prediction time (`em_prior.py`) failed.** Without calibration it hurts on the holdout by 0.02–0.2. With temperature calibration and the model's implicit prior it scores +0.011 on v03 but −0.005 on v06, so it is not reliable.
