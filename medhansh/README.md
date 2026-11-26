# Medhansh's pipeline for ML Project 4 ("Listening Past the Noise")

This is a self-contained pipeline that lives next to the team's `arena/`. It uses its
own features and CV protocol, so its predictions are a second, independent view that can
be blended with the team's models.

## What is different from the arena pipeline

1. **Features** (`p4/features.py`): 1,012 clip-level numbers from librosa, plus 96
   bag-of-frames numbers (k-means histogram and GMM posteriors).
   - MFCC 1–40 with 7 statistics each, plus deltas.
   - Log-mel and loudness-normalised spectral shape, with per-band percentiles.
   - Spectral descriptors and chroma.
   - Modulation spectrum: share of envelope energy in 0.25–16 Hz, per band group.
   - Temporal: onset rate, envelope periodicity, attack position, dynamics.
   - Extraction takes about 70 s for all 7,196 clips on 18 cores.
2. **Class-precision weighting** (`--strategy classrel`): each noisy row is weighted by
   the estimated precision of its *observed* class, `P(true = o | observed = o)`.
   - Precision comes from EM over the true label (`p4/labels.py`), run against a model
     trained on verified clips only, so the noise cannot leak into the estimate.
   - It recovers about 40% noise overall. Precision goes from C40 0.13, C04 0.17 and
     C24 0.28 up to C15 0.92 and C21 0.97, consistent with `EDA.md`.
3. **Weighted LDA → cosine kNN** and **weighted LDA → label propagation**
   (`p4/models.py`).
   - Propagation is transductive: one kNN graph spans training, validation and test
     clips, and the seeds are the precision-weighted labels.
4. **Class-aware CV** (`run.py`): 5-fold over all 620 checked clips, with noisy rows always
   in training. MAP@3 is reported three ways:
   - `plain`
   - `uniform`: every class weighted equally.
   - `trainmix`: rows and predictions moved to the training label mix.

   Models are chosen on the mean of uniform and trainmix.

## Results so far (5-fold CV on the 620 checked clips, MAP@3)

| Run | Strategy | Models | Plain | Uniform | Trainmix |
|---|---|---|---|---|---|
| `noisy_lin` | all rows, weight 1 | LogReg + LDA-kNN | 0.814 | 0.819 | 0.823 |
| `w005_lin` | team-style, noisy weight 0.05 | LogReg + LDA-kNN | 0.802 | 0.814 | 0.831 |
| `em_lin` | EM soft labels (init: given labels) | LogReg + LDA-kNN | 0.807 | 0.818 | 0.829 |
| `emchk_lin` | EM soft labels (init: verified-only model) | LogReg + LDA-kNN | 0.779 | 0.775 | 0.806 |
| `classrel_lin` | class-precision weights | LogReg + LDA-kNN | 0.813 | 0.823 | 0.832 |
| `classrel_prop` | class-precision weights | LDA label propagation (alpha 0.5) | 0.821 | 0.826 | 0.833 |
| `blend4` | blend of 4 runs above | — | 0.820 | 0.831 | 0.842 |

Takeaways:

- **Hard or soft per-clip relabelling hurts**, as the team found. Per-class precision
  weights help.
- **LDA-kNN prefers full-weight noisy rows, while LogReg prefers low weight.** Blending
  the different weightings gives the largest gain.
- **Saerens prior re-estimation on the test set hurts**, by about 0.03 in a simulated
  shift, so the submission variants are `uniform` and `trainmix`.

The full log is in `results/experiments.csv`.

## Usage (from this folder; the data lives in the repo's `data/`)

```powershell
python -m venv --without-pip .venv
python -m pip --python .venv\Scripts\python.exe install -r requirements.txt
.venv\Scripts\python.exe -I run.py --data ..\data --features-only
.venv\Scripts\python.exe -I run.py --data ..\data --strategy classrel --w-checked 1 --models logreg,ldaknn --tag classrel_lin
.venv\Scripts\python.exe -I run.py --data ..\data --strategy classrel --w-checked 1 --models ldaprop.a5 --param ldaprop.a5:alpha=0.5 --tag classrel_prop
.venv\Scripts\python.exe -I tools\blend.py --tags classrel_lin classrel_prop --out my_blend
```

- Each run writes `submissions/<tag>_{uniform,trainmix,...}.csv` and
  `artifacts/<tag>.joblib` with out-of-fold and test probabilities.
- Model variants take a dot suffix plus `--param name:key=value`.
- On Windows, keep the virtual environment on a short path. pip fails beyond the
  260-character `MAX_PATH` limit.

## Rule compliance

- Only the competition files are used, with allowed libraries and model families:
  LDA, kNN, label propagation, logistic regression, EM, k-means, GMM and tree ensembles.
- There are no neural networks, pretrained models or AutoML.
- Test features are used without labels, for propagation and covariate-shift weights,
  as label propagation and self-training are explicitly allowed.
- No labels come from listening.
- An LLM assistant (Claude) helped write this code, which the rules allow. It produced no
  labels or predictions.

## Sanity checks without the data

- `tools/check_em.py`: EM recovers a known noise rate (0.277 vs 0.278) and a skewed test prior.
- `tools/check_pipeline.py`: all strategies on synthetic features with label noise.
- `tools/make_synthetic.py` plus `run.py --fast`: the full audio pipeline end to end.
