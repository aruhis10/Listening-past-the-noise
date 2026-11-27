# Listening Past the Noise — Group 13 Pipeline

## 1. Task and dataset

The project classifies short audio recordings into 41 sound categories. The supplied dataset contains 5,604 training clips, 1,592 test clips, and 620 verified training labels. The training CSV has a `checked` field:

- `checked = 1`: the supplied class label is verified.
- `checked = 0`: the supplied class label may be incorrect.

The evaluation metric is MAP@3. For every test recording, the submission must rank three distinct category codes.

The repository has two generations of code:

- The root-level scripts and notebook preserve an earlier model whose matched five-fold checked-label CV score is 0.833871.
- `best_model_0836/` contains the later selected Round 4 pipeline, reported to have achieved the best public score of 0.836.

This document focuses on the later `best_model_0836` pipeline and explains how the earlier stages feed into it.

## 2. End-to-end architecture

```text
Competition metadata + WAV recordings
                  |
                  v
         Audio preprocessing
                  |
                  v
       Multi-resolution features
                  |
          +-------+-------+
          |               |
          v               v
   Clip-level stats   Frame descriptors
          |               |
          |               v
          |          GMM dictionaries
          |               |
          |               v
          |         Fisher vectors
          |               |
          +-------+-------+
                  |
                  v
       Scaling / PCA / normalisation
                  |
          +-------+--------------------+
          |                            |
          v                            v
   Supervised SVMs              Graph learning
          |                            |
          +--------------+-------------+
                         |
                         v
                Probability predictions
                         |
                         v
          Round 2: richer graph features
                         |
                         v
          Round 3: spectrogram patch graphs
                         |
                         v
       Round 4: modulation/context features
                         |
                         v
          Reciprocal-neighbour diffusion
                         |
                         v
                 Final ensemble
                         |
                         v
             Rank top 3 classes per clip
                         |
                         v
                  Submission CSV
```

## 3. Audio preprocessing

The main feature implementation is in `best_model_0836/improve.py`.

For every WAV recording:

1. Load the waveform as `float32`.
2. If it has multiple channels, average the channels to make mono audio.
3. Record the original duration.
4. Resample to 22,050 Hz if necessary.
5. Pad recordings shorter than 4,096 samples with zeros.
6. Calculate peak amplitude and RMS level.
7. Divide the waveform by its peak amplitude.

Peak normalisation is:

\[
y'[n] = \frac{y[n]}{\max_n |y[n]|}
\]

This reduces amplitude-scale differences between recordings. The original duration, peak and RMS values are also retained as numerical metadata.

Unlike the earlier description of the project, this implementation uses two feature resolutions:

| FFT size | Hop length | Mel bands |
|---:|---:|---:|
| 2,048 | 512 | 96 |
| 512 | 256 | 64 |

The larger FFT captures finer frequency resolution. The smaller FFT captures more local, rapidly changing sound patterns.

## 4. Multi-resolution feature extraction

For each resolution, the pipeline computes an STFT magnitude spectrum, squares it to obtain power, and converts it to a mel spectrogram.

The mel spectrogram is converted to decibels with an 80 dB dynamic-range limit. Forty MFCCs are then extracted, together with their first and second temporal derivatives.

### 4.1 Log-mel spectrogram

The mel spectrogram groups frequency energy into perceptually spaced frequency bands. Its values describe how energy is distributed over time.

It is useful because sound categories often differ in their frequency-energy patterns.

### 4.2 MFCC

Mel-Frequency Cepstral Coefficients compactly describe the spectral envelope of a recording.

The model does not use only one MFCC vector. It calculates MFCCs for every short-time frame and later summarises how those coefficients vary across the recording.

### 4.3 Delta and delta-delta MFCCs

- Delta MFCCs describe how MFCC values change between neighbouring frames.
- Delta-delta MFCCs describe how those changes themselves vary.

They add temporal information. For example, a steady hum and a sound whose frequency rapidly changes may have similar average spectral energy but different delta features.

### 4.4 Additional features

At the larger FFT resolution, the implementation also extracts:

- Chroma: energy distribution over 12 pitch classes.
- Spectral contrast: difference between spectral peaks and valleys.
- Spectral centroid: approximate centre of spectral energy.
- Spectral bandwidth: spread of spectral energy.
- Spectral rolloff: frequency below which a chosen fraction of energy lies.
- Spectral flatness: whether energy is noise-like or concentrated in peaks.
- Zero-crossing rate: frequency with which the waveform changes sign.
- RMS energy: short-time signal energy.

Frames are considered active when their RMS is greater than 5% of the maximum frame RMS. If fewer than three active frames remain, all frames are retained.

## 5. Clip-level statistical representation

The frame features have a variable number of time steps, but the models need a fixed-length vector for every recording.

The `summarize` function computes the following statistics along time:

- Mean
- Standard deviation
- 10th, 50th and 90th percentiles
- Skewness
- Kurtosis

The implementation also appends the mean and standard deviation of active log-mel frames.

These statistics preserve more than the average sound profile. They describe how much a sound varies, whether its values are asymmetric, and whether it has unusually extreme frames.

Duration, peak amplitude and RMS are included as additional metadata features.

The resulting feature vector is cached for every training and test clip. The extraction is parallelised and can resume from existing per-clip caches.

## 6. Frame descriptors and Fisher vectors

In addition to clip-level statistics, each recording retains a sequence of frame descriptors.

Each descriptor combines:

- The first 30 MFCC coefficients.
- The first 15 delta-MFCC coefficients.
- The first 15 delta-delta-MFCC coefficients.

This produces a 60-dimensional descriptor for each retained active frame. At most 240 frames are sampled from a recording.

The frame descriptors are used to construct Fisher vectors.

### 6.1 Gaussian Mixture Model dictionary

A Gaussian Mixture Model (GMM) models the distribution of frame descriptors as a mixture of Gaussian components.

The pipeline fits a diagonal-covariance GMM using only unchecked training recordings. It samples up to 35 frames from each unchecked clip and caps the fitting pool at 65,000 frames.

The frame descriptors are standardised before fitting. The selected dictionary sizes include 16, 32 and 64 Gaussian components.

The GMM acts as an unsupervised dictionary of common acoustic patterns.

### 6.2 Responsibilities

For every frame, the GMM calculates the probability that the frame belongs to each Gaussian component. These probabilities are called responsibilities.

For a recording, the pipeline aggregates the responsibilities and the first and second moments of the frame descriptors.

### 6.3 Fisher vector construction

The aggregated statistics are compared with the fitted GMM's means and variances. The resulting Fisher vector describes how the recording's acoustic-pattern distribution differs from the background GMM.

The implementation concatenates first-order and second-order statistics, applies signed square-root compression, and L2-normalises the result.

The Fisher vector provides a fixed-length representation that captures the distribution of local sound patterns, rather than only global summary statistics.

## 7. Feature scaling and PCA

The pipeline uses `StandardScaler` and PCA for several feature views.

A key design choice is that the unsupervised scaler and PCA transformations are fitted on unchecked training examples, not on the held-out checked validation examples.

PCA reduces feature dimensionality and can whiten the resulting components. Whitening adjusts component scales so that high-variance components do not automatically dominate.

Some feature views combine clip statistics and Fisher vectors. The combined representation gives the graph access to both global recording characteristics and local acoustic-pattern distributions.

## 8. Checked-label validation and noisy-label handling

The verified labels are the reliable source of supervised evaluation.

For each validation fold:

- The held-out checked examples are used only for validation.
- The other checked examples are used for supervised training.
- Unchecked examples can be included in the training pool with configured weights.
- Validation labels are not used as graph seeds.

The pipeline uses stratified folds to approximately preserve class proportions.

### 8.1 Sample weights

Checked examples receive full trust. Unchecked examples can receive lower weights.

The optional cleaner first trains an SVM using checked training examples. It examines where the supplied unchecked label ranks under this teacher model:

| Rank of supplied unchecked label | Relative reliability |
|---|---:|
| First | 1.00 |
| Second | 0.50 |
| Third | 0.25 |
| Lower than third | 0.05 |

These reliability values reduce the influence of likely incorrect unchecked labels.

The pipeline also supports class-prior weighting to reduce distortions caused by different class frequencies.

## 9. Supervised models

The earlier model search includes multiple classical classifiers:

- RBF Support Vector Machines (SVMs).
- Extra Trees.
- LightGBM.

An RBF SVM uses a kernel to model non-linear relationships between feature vectors. It is particularly useful when classes form complex boundaries in the feature space.

Extra Trees combine many randomised decision trees. LightGBM uses gradient-boosted decision trees.

The frozen pipeline uses selected configurations rather than searching for new hyperparameters during exact replay.

SVM decision scores are converted to class probabilities using softmax. These probability distributions are later combined with graph predictions.

## 10. Graph-based label propagation

A graph treats every recording as a node. Similar recordings are connected by edges.

The graph is built from feature distances. Nearby recordings receive stronger connections than distant recordings.

The checked training recordings provide labelled seed nodes. Unchecked training recordings and test recordings contribute to the graph structure.

The graph propagation process spreads class information from labelled nodes to connected nodes. This allows the model to use similarities among recordings even when many training labels are uncertain.

The root README reports that the earlier frozen ensemble uses a 64% graph-propagation component based on combined clip statistics and 64-component Fisher vectors, with class-prior calibration.

### Transductive learning

The graph uses the training and test audio together to construct its neighbourhood structure.

This is called transductive learning: the model can use the distribution and relationships of the supplied test recordings, even though their labels remain unknown.

The validation labels are not used as graph seeds. However, validation/test feature relationships are used to construct the graph, so the validation protocol is transductive rather than a fully isolated inductive evaluation.

## 11. Round 2 and Round 3 improvements

The repository's later rounds extend the original feature and graph representations.

The selected Round 4 pipeline depends on the earlier stages, so they are part of the full retraining sequence.

The later stages add richer acoustic representations and neighbourhood structures, rather than replacing the entire original pipeline with a neural network.

The project continues to use classical signal processing, GMMs, PCA, SVMs, and graph methods.

## 12. Round 4: spectrotemporal modulation and context

The Round 4 implementation is in `best_model_0836/round4.py`.

It extracts additional features from cached log-spectrogram and PCEN representations.

### 12.1 HPSS-style stationary/transient separation

The implementation applies median filters along time and frequency axes to estimate different spectrogram structures.

It creates soft masks for the two estimated components and extracts MFCCs, delta-MFCCs, and summary statistics from each.

This helps distinguish relatively stationary sound structures from transient or changing structures.

### 12.2 Gabor modulation features

Gabor filters detect patterns that vary over time and frequency.

The implementation uses temporal modulation rates of 0.5, 1, 2, 4, 8 and 16 Hz, alongside frequency-direction filters.

These features help describe patterns such as:

- Repeated pulses.
- Rapid changes.
- Sweeping sounds.
- Rhythmic modulation.
- Slow versus fast acoustic variation.

The filter responses are summarised using means, standard deviations and quantiles.

Additional PCEN modulation summaries are calculated at multiple smoothing scales.

### 12.3 PCA of new feature families

The old, HPSS-style and Gabor feature families are scaled and projected using PCA.

The resulting 64-dimensional representations are normalised. Some variants also retain variance weighting.

The old and new feature families can be combined into another PCA representation.

This gives the later graph models a richer description of each recording.

### 12.4 Reciprocal-neighbour and shared-neighbour context

The Round 4 code constructs a context graph from nearest-neighbour distances.

A reciprocal neighbour is a recording that appears in both recordings' nearest-neighbour lists.

Reciprocal connections receive stronger treatment than one-way nearest-neighbour connections.

The code also calculates shared-neighbour similarity. Two recordings are considered more contextually similar when they share many neighbours.

This can improve robustness over relying on raw feature distance alone.

### 12.5 Metric learning

Round 4 also includes a supervised linear metric-learning component based on neighbourhood component analysis (NCA).

The objective learns a linear transformation of the feature space so that same-class examples become easier to identify as neighbours.

Regularisation keeps the learned transformation from moving too far from its initial representation.

## 13. Final Round 4 ensemble

The selected Round 4 model combines three probability components.

| Component | Weight |
|---|---:|
| Round 3 model | 72.25% |
| Reciprocal-neighbour diffusion | 15.00% |
| Gabor/acoustic diffusion | 12.75% |
| **Total** | **100%** |

Before blending, the component probabilities are square-root tempered.

For a probability \(p_c\), the transformation is:

\[
p'_c = \frac{\sqrt{p_c}}{\sum_j \sqrt{p_j}}
\]

This softens very confident probability distributions, giving lower-probability alternatives relatively more influence.

The final probability is:

\[
P_{\text{final}} =
0.7225P_{\text{Round 3}} +
0.15P_{\text{reciprocal}} +
0.1275P_{\text{Gabor}}
\]

The result is normalised and ranked to obtain the top three classes.

## 14. MAP@3 evaluation

For each recording, the model ranks all 41 categories and retains the three highest-probability classes.

The score is:

\[
AP@3 =
\begin{cases}
1 & \text{correct class ranked first}\\
1/2 & \text{correct class ranked second}\\
1/3 & \text{correct class ranked third}\\
0 & \text{otherwise}
\end{cases}
\]

The final MAP@3 is the average over evaluated recordings.

This metric rewards a correct class even when it is not the model's first choice.

The repository reports Round 4 matched five-fold checked-label CV increasing from 0.842742 to 0.862097 overall MAP@3, and from 0.853049 to 0.871037 class-balanced MAP@3. These are cross-validation measurements, not public leaderboard results. The reported public score remains 0.836.

## 15. Final inference and submission

The final output contains one row for every test recording.

For each recording:

1. Read its final 41-class probability vector.
2. Sort classes by descending probability.
3. Select the three highest-ranked category codes.
4. Verify that all three codes are distinct and valid.
5. Write the recording ID and the three space-separated codes to the submission CSV.

The submission contains 1,592 rows, one for each test recording.

## 16. Reproducing the selected pipeline

### Exact replay of the saved public-best submission

From `best_model_0836/`, install the pinned dependencies and run:

```bash
python -m pip install -r requirements-tested.txt
python run_best.py
```

This verifies the saved artifact hashes, recombines the frozen component probabilities, checks the final probabilities and submission hash, and recreates the ZIP file. It does not retrain the models.

### Full retraining

After extracting the competition data into `best_model_0836/project4/`, run:

```bash
python run_best.py --retrain --jobs 2
```

The retraining entry point runs the feature, Fisher, original model, refinement, advancement, and Round 4 stages in sequence. Existing caches are reused.

## 17. Important distinction: replay versus retraining

The repository supports two different workflows:

- **Replay:** Uses the already saved component predictions and artifacts to reproduce the exact public-best submission. Audio files are not required.
- **Retraining:** Recomputes features and model stages from the competition audio. The original competition data is required, and small numerical differences can occur across platforms or dependency versions.

The exact replay is designed to reproduce the known 0.836 submission. Retraining executes the selected pipeline; it is not an automatic search for a better model.

## 18. Complete pipeline in one sequence

1. Load metadata and WAV files.
2. Convert audio to mono, resample to 22,050 Hz, pad short recordings, and normalise amplitude.
3. Extract two resolutions of log-mel, MFCC, delta, delta-delta, chroma, contrast, and spectral features.
4. Aggregate frame features into clip-level statistical vectors.
5. Retain frame descriptors for GMM-based Fisher representations.
6. Fit GMM dictionaries using unchecked training audio and encode each recording as a Fisher vector.
7. Scale, reduce and normalise feature representations.
8. Train supervised SVM and tree models while giving verified labels greater importance.
9. Construct similarity graphs and propagate labels from checked training examples.
10. Add the later-round acoustic and spectrogram representations.
11. In Round 4, extract stationary/transient and Gabor modulation features.
12. Build reciprocal-neighbour and shared-neighbour context graphs.
13. Blend Round 3, reciprocal-neighbour and Gabor/acoustic diffusion probabilities.
14. Rank the 41 classes and select the top three.
15. Verify the submission and write the final CSV/ZIP.
