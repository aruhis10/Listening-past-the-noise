# Listening Past the Noise — Pipeline

## 1. Problem Setup

The project performs multi-class audio classification on short, real-world mono WAV recordings. Each recording belongs to one sound category (`C00`, `C01`, ...).

The training metadata contains:

- `id`: audio clip identifier.
- `label`: supplied category.
- `checked`: whether the supplied label has been verified (`1`) or is potentially noisy (`0`).

Checked examples are treated as reliable labels. Unchecked examples can contain incorrect labels. Test labels are treated as clean for evaluation purposes, and each test prediction must contain up to three ranked category codes. The evaluation metric is **MAP@3**.

The central challenge is therefore twofold:

1. Extract useful representations from raw audio without relying on pretrained audio embeddings or deep neural networks.
2. Learn from the training set while accounting for potentially incorrect labels.

## 2. End-to-End Pipeline

```text
Training metadata + training WAV files       Test metadata + test WAV files
                    |                                      |
                    +------------------+-------------------+
                                       |
                              Audio loading
                                       |
                     Mono conversion and resampling
                                       |
                      Peak normalisation and trimming
                                       |
                         Short-clip padding
                                       |
                         Audio representation
                          /                 \
                         /                   \
             Frame-level features       Clip-level features
             MFCC + MFCC deltas          Statistical summaries
                         |                   |
                         |             Feature standardisation
                         |             and optional PCA
                         |                   |
             Optional audio vocabulary / segment features
                         \                   /
                          \                 /
                       Model training and prediction
                                       |
                         Checked-only cross-validation
                                       |
                       MAP@3 evaluation and comparison
                                       |
                     Noise-aware training improvements
                                       |
                        Final test probabilities
                                       |
                         Rank top three classes
                                       |
                            Submission CSV
```

## 3. Data Loading and Audio Preprocessing

The feature extraction implementation is in `src/features.py`.

### 3.1 Loading audio

Each WAV file is read using `soundfile` as a `float32` array.

- If a recording has multiple channels, the channels are averaged to produce a mono signal.
- The original sample rate and original duration are retained as metadata.
- Every clip is resampled to a common sample rate of **22,050 Hz**.

Using a common sample rate ensures that the same frequency and time settings are applied to every recording.

### 3.2 Peak normalisation

The maximum absolute amplitude (peak) is calculated.

If the peak is non-zero, the waveform is divided by that value:

\[
y_{\text{normalised}}[n] =
\frac{y[n]}{\max_n |y[n]|}
\]

This scales the largest absolute sample to 1 and reduces variation caused purely by recording amplitude.

The implementation also records:

- Original peak amplitude.
- Global RMS level in decibels.
- Original duration.

### 3.3 Silence trimming

Leading and trailing silence are removed using `librosa.effects.trim` with a 40 dB threshold.

The code keeps the original signal if trimming would leave fewer than one FFT window of audio. It also records the resulting trimmed duration.

A silence ratio is calculated later from frame-level RMS values. This helps distinguish clips with substantial silence from clips containing continuous sound.

### 3.4 Handling very short clips

The implementation uses an FFT window size of 1,024 samples.

If a clip is shorter than this minimum length, zeros are appended until it reaches the required length. This prevents the short recording from failing during spectral feature extraction.

The implementation's feature extraction code does not window long clips at this stage; optional overlapping segment-level training is described separately in Section 8.

## 4. Feature Extraction

The pipeline converts each waveform into numerical features that describe its frequency content, energy, texture, and changes over time.

It creates two representations:

1. **Clip-level statistical features:** one fixed-length feature vector per recording.
2. **Frame-level features:** a sequence of feature vectors per recording, retained for later audio-vocabulary or GMM-based representations.

The implementation uses:

| Parameter | Value |
|---|---:|
| Sample rate | 22,050 Hz |
| FFT size | 1,024 |
| Hop length | 512 |
| Mel bands | 64 |
| MFCC coefficients | 30 |

### 4.1 Short-time Fourier transform

The waveform is divided into overlapping frames. An FFT is applied to each frame to obtain its frequency representation.

The implementation computes the magnitude-squared STFT:

\[
S = |\operatorname{STFT}(y)|^2
\]

This representation describes how the signal's frequency energy changes over time.

### 4.2 Mel spectrogram and log-mel features

The power spectrogram is converted into a 64-band mel spectrogram.

Mel bands group frequencies according to the mel scale, which gives more resolution to lower frequencies and a perceptually motivated representation of sound.

The mel energies are converted to decibels:

\[
L = 10\log_{10}\left(\frac{E}{E_{\text{ref}}}\right)
\]

The implementation uses a maximum-based reference and clips the dynamic range to 80 dB.

### 4.3 MFCC features

Thirty Mel-Frequency Cepstral Coefficients (MFCCs) are extracted from the log-mel representation.

MFCCs compactly describe the spectral envelope of a sound. They are useful for distinguishing sound categories with different frequency characteristics.

For example, a low-frequency rumble and a high-frequency hiss tend to produce different MFCC patterns.

### 4.4 Delta and delta-delta MFCCs

MFCCs describe the spectral characteristics of individual frames. Their derivatives describe how those characteristics change over time.

- **Delta MFCCs (\(\Delta\))** represent the first-order temporal change.
- **Delta-delta MFCCs (\(\Delta^2\))** represent the second-order change or acceleration.

The code calculates both using `librosa.feature.delta`. If there are too few frames for a valid delta calculation, zero-valued matrices are used instead.

### 4.5 Additional spectral and temporal features

The implementation extracts several complementary features:

| Feature | What it captures |
|---|---|
| Spectral centroid | The approximate centre of spectral energy; often associated with brightness |
| Spectral bandwidth | How spread out the spectral energy is around the centroid |
| Spectral rolloff | The frequency below which a chosen proportion of spectral energy lies |
| Spectral flatness | Whether the spectrum is noise-like or concentrated in tonal peaks |
| Zero-crossing rate (ZCR) | How frequently the waveform changes sign |
| RMS energy | Signal energy over time |
| Spectral contrast | Difference between spectral peaks and valleys across frequency bands |
| Chroma | Distribution of energy across pitch classes |
| Onset strength | Strength of newly occurring sound events |

The pipeline also calculates:

- **Onset rate:** number of detected onsets per second of trimmed audio.
- **Onset autocorrelation peak:** a normalised autocorrelation-based cue that captures repeated or periodic onset patterns.
- **Silence ratio:** fraction of frames whose RMS is below 1% of the maximum frame RMS.

These features complement MFCCs by capturing properties such as noisiness, rhythm, repeated events, and energy distribution.

## 5. Converting Frame Features into Clip-Level Features

Most extracted features are sequences over time. Classical machine-learning models generally require a fixed-length vector for each recording.

The pipeline therefore summarises each frame-level feature dimension across the duration of the clip.

For a feature sequence \(x_1, x_2, \ldots, x_T\), the implementation calculates:

- Mean
- Standard deviation
- Minimum
- Maximum
- 10th percentile
- 50th percentile (median)
- 90th percentile
- Skewness
- Kurtosis

The full set of statistics is used for MFCCs, delta MFCCs, spectral features, and spectral contrast. A smaller set of statistics is used for selected representations such as log-mel, delta-delta MFCC, and chroma.

The resulting fixed-length feature vector is augmented with clip metadata such as duration, trimmed duration, original sample rate, peak amplitude, RMS level, and silence ratio.

**Why this step matters:** Two recordings may have similar average spectral characteristics but very different variation over time. Standard deviation, percentiles, skewness, and kurtosis help preserve information about that variation.

## 6. Frame-Level Feature Storage

In addition to the statistical vector, each clip produces a frame-level matrix containing:

\[
[\text{MFCCs}, \Delta\text{MFCCs}]
\]

With 30 MFCC coefficients and 30 delta coefficients, each frame has 60 values.

The matrix is stored as `float16` to reduce storage requirements. These frame sequences can be used by later stages such as:

- Bag-of-Audio-Words (BoAW).
- GMM-based audio representations.
- Segment-level modelling.

These representations preserve local frame information that can be lost when a whole recording is reduced to summary statistics.

## 7. Feature Extraction Across the Dataset and Caching

The extraction script processes both the training and test splits.

For each split:

1. Read the clip IDs from the corresponding CSV file.
2. Locate each WAV file under `data/audio/train` or `data/audio/test`.
3. Extract its statistical feature dictionary and frame-level matrix.
4. Run extraction in parallel using `joblib`.
5. Assemble the clip-level dictionaries into a DataFrame indexed by clip ID.
6. Save the DataFrame and frame matrices to disk.

The outputs are:

| Output | Contents |
|---|---|
| `features/train_stats.pkl` | Training clip-level feature table |
| `features/test_stats.pkl` | Test clip-level feature table |
| `features/train_frames.npz` | Training frame-level MFCC and delta matrices |
| `features/test_frames.npz` | Test frame-level MFCC and delta matrices |

If an individual clip fails during extraction, `_safe_extract` catches the exception, prints the failed path, and returns a failure indicator with a zero placeholder frame matrix. This prevents one problematic recording from stopping the entire extraction run.

The extraction can be run with:

```bash
python -m src.features --data data --out features --jobs 14
```

## 8. Additional Feature Representations in the Project Plan

The project plan describes further representations built on top of the cached frame-level features. These are extensions to the basic feature-extraction implementation.

### 8.1 Bag-of-Audio-Words (BoAW)

BoAW converts frame-level audio descriptors into a histogram representation.

1. Collect MFCC and delta-MFCC frame vectors.
2. Fit k-means to group similar frame vectors into clusters.
3. Treat each cluster centre as an audio codeword.
4. Assign each frame to its closest codeword.
5. Count codeword occurrences in each recording.
6. Apply TF-IDF weighting to reduce the influence of very common codewords.

The resulting histogram describes the types and relative frequency of local audio patterns in a recording.

### 8.2 GMM-based representations

A Gaussian Mixture Model (GMM) can be fitted to frame-level descriptors to model the distribution of audio patterns.

The plan proposes a universal background GMM and posterior-weighted mean offsets, producing a compact representation related to a Fisher vector.

This captures how a recording's frame distribution differs from the overall audio distribution.

### 8.3 Segment-level training

The plan also proposes splitting long recordings into overlapping windows of approximately 1–2 seconds.

- Each window inherits the label of its original recording.
- The model predicts a probability distribution for each window.
- Window probabilities are averaged to obtain the recording-level prediction.

This can provide more training examples and reduce the impact of large differences in recording duration. It is an optional planned extension rather than part of the current `src/features.py` extraction flow.

## 9. Checked-Only Cross-Validation

The evaluation logic is implemented in `src/cv.py`.

Because unchecked training labels may be incorrect, using them as validation targets would make the validation score unreliable. The pipeline therefore evaluates only on checked training examples.

### 9.1 Stratified folds

The checked examples are separated from unchecked examples.

`StratifiedKFold` divides the checked examples into folds while approximately preserving the class distribution in each fold.

The default configuration uses five folds.

### 9.2 Training and validation within each fold

For each fold:

- **Training set:** all unchecked examples plus the checked examples belonging to the other folds.
- **Validation set:** only the checked examples belonging to the held-out fold.

This allows the model to use the full unchecked pool for training while ensuring that validation is measured against verified labels.

### 9.3 Multiple random seeds

The cross-validation routine can repeat the fold procedure using multiple random seeds.

It reports:

- Mean MAP@3 across folds for each seed.
- Mean and standard deviation across seed-level scores.
- Pooled out-of-fold probabilities for checked examples.

Repeated splits help reveal whether a model's score is stable or unusually dependent on one particular partition.

## 10. MAP@3 Evaluation

The competition evaluates the ranking of the three predicted classes rather than only the single most likely class.

For one recording, the score is:

\[
AP@3 =
\begin{cases}
1 & \text{if the correct class is ranked first}\\
\frac{1}{2} & \text{if the correct class is ranked second}\\
\frac{1}{3} & \text{if the correct class is ranked third}\\
0 & \text{otherwise}
\end{cases}
\]

The overall MAP@3 is the average across all evaluated recordings:

\[
MAP@3 = \frac{1}{N}\sum_{i=1}^{N} AP@3_i
\]

The implementation first sorts each row of class probabilities in descending order and selects the three highest-probability classes. It then compares these ranked predictions with the verified ground-truth labels.

A correct first prediction receives the highest score. A correct second or third prediction still receives partial credit.

## 11. Model Training and Noise-Aware Learning

The project plan proposes classical machine-learning models operating on the extracted representations.

### 11.1 Planned model families

- **LightGBM, XGBoost, and CatBoost:** gradient-boosted tree models for clip-level statistical features.
- **RBF SVM:** a non-linear classifier using standardised features.
- **Logistic regression:** a probabilistic linear classifier, also suitable for combining model outputs.
- **k-nearest neighbours:** predicts based on similar feature vectors and can provide complementary ensemble predictions.

The plan proposes comparing models using checked-only cross-validation and combining their class probabilities through weighted averaging or stacking.

### 11.2 Giving checked examples more importance

Checked examples have verified labels, while unchecked examples may be noisy.

The planned sample-weighting approach assigns a larger training weight to checked examples:

\[
w_i =
\begin{cases}
w & \text{if example } i \text{ is checked}\\
1 & \text{if example } i \text{ is unchecked}
\end{cases}
\]

The value of \(w\) is selected using checked-only cross-validation.

### 11.3 Estimating noise by class

A model is trained using checked examples and used to predict unchecked examples.

For each class, the predicted classes are compared with the supplied unchecked labels. The disagreement rate provides an estimate of how noisy that class's unchecked labels may be.

This is useful because the amount of label noise may differ across categories.

### 11.4 Cross-validated filtering and relabelling

The plan proposes generating out-of-fold predictions for unchecked examples.

For an unchecked example:

- If the model assigns low probability to its supplied label, the example may be considered suspicious.
- If another class is predicted with sufficient confidence, the example may be relabelled.
- Alternatively, a highly suspicious example may be removed from training.

The model is then retrained on the filtered or relabelled dataset.

Out-of-fold predictions are important because they reduce the risk of using a model's overly optimistic predictions on examples it has already trained on.

### 11.5 Soft labels and EM-style refinement

Instead of treating every supplied label as certainly correct, the plan proposes combining the original label with the model's predicted probability distribution:

\[
\tilde{y} =
\alpha \cdot \operatorname{onehot}(y_{\text{given}})
+
(1-\alpha)\cdot p_{\text{model}}
\]

Here:

- \(y_{\text{given}}\) is the supplied label.
- \(\operatorname{onehot}(y_{\text{given}})\) is its one-hot representation.
- \(p_{\text{model}}\) is the model's predicted class-probability distribution.
- \(\alpha\) controls how much trust is placed in the supplied label.

The plan proposes choosing \(\alpha\) according to the estimated noise level of each class and repeating the refinement for a small number of rounds.

### 11.6 Optional self-training

The plan also describes adding high-confidence test predictions as pseudo-labelled training examples, with relatively low training weights.

This is a planned extension and is separate from the basic feature extraction and checked-only cross-validation code.

## 12. Final Prediction and Submission Generation

After selecting and training the model, the pipeline obtains a probability for every class for each test recording.

For each test example:

1. Sort the class probabilities from highest to lowest.
2. Select the three highest-ranked classes.
3. Convert the class indices into their corresponding category codes.
4. Join the three codes into a space-separated string.
5. Write the result alongside the recording ID in a CSV file.

The submission-generation function in `src/cv.py` follows this format:

```text
id,label
audio_001,C04 C12 C02
audio_002,C01 C07 C03
```

The first class is the model's strongest prediction, followed by the second- and third-ranked alternatives.

## 13. Model-Version Progression

The project plan describes three progressively more capable versions of the pipeline.

| Version | Pipeline | Purpose |
|---|---|---|
| V1 — Baseline | MFCC mean and standard deviation + LightGBM, treating all labels as clean | Establish a reference score |
| V2 — Noise-aware | Full statistical feature set + checked-sample weighting + cross-validated filtering or relabelling + tuned gradient boosting | Measure the benefit of richer features and label-noise handling |
| V3 — Best | V2 + BoAW/GMM representations + optional segment-level training + soft-label refinement + SVM/LR/kNN/GBM ensemble + optional self-training | Combine complementary representations and noise-aware learning |

Each version is compared using checked-only CV MAP@3. The selected model then generates ranked top-three predictions for the test set.

## 14. Pipeline Summary

The complete approach follows this sequence:

1. Load training and test metadata and their corresponding WAV files.
2. Convert recordings to mono and resample them to 22,050 Hz.
3. Normalise audio, trim silence, and pad very short clips.
4. Extract log-mel, MFCC, delta-MFCC, spectral, energy, chroma, and onset features.
5. Aggregate frame-level features into fixed-length clip-level statistical vectors.
6. Cache both clip-level statistics and frame-level MFCC representations.
7. Train classical machine-learning models using the extracted features.
8. Validate through stratified folds in which only checked examples are used for validation.
9. Compare models using MAP@3.
10. Improve training with checked-sample weighting and the planned noise-estimation, filtering, relabelling, and soft-label methods.
11. Optionally incorporate BoAW/GMM representations, segment-level training, and self-training.
12. Predict class probabilities for test recordings.
13. Rank the top three classes and write the submission CSV.
