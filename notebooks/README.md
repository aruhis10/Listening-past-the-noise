# Final model notebooks (Kaggle sub-v16, public LB 0.87728)

These notebooks follow the course's pre-deadline instructions: save the trained artifacts, use identical
feature extraction for training and inference, and time a full inference run on the test set.

| File | What it does |
|---|---|
| `01_train_final.ipynb` | Training. Extracts every feature of the 5,604 training clips and fits the unsupervised frame encoders (one bag-of-frames codebook and one Fisher-vector GMM per feature seed). Saves everything inference needs to `artifacts/` with `joblib`. |
| `02_inference_final.ipynb` | Inference. Loads the artifacts and extracts the 1,592 test clips' features with **the same functions**. Runs the final model and writes `submission.csv`. Times the whole run and compares the result with the submitted file. |
| `final_pipeline.py` | The shared code both notebooks call: feature extraction, models, post-processing. |
| `vendor/arena/graph/lp.py`, `vendor/arena/sandbox/kit.py` | Aruhi's graph label propagation and its class list. These are unchanged copies from `prajeet/blend-fusion` (the version that rebuilt the v09 graph used in the final model). |

## The final model

This is Prajeet's pk09a, submitted from Medhansh's account and tagged `sub-v16-2026-11-27`:

- **v4ust seed bag (weight 0.6).** Four-view LDA label propagation (Medhansh):
  - The four views are our clip features + bag-of-frames, Fisher vectors, team clip statistics and team frame blocks.
  - Seed weights come from class precision, and the model uses self-training.
  - It is averaged over 9 feature seeds, each the average of its 5 cross-validation fold models.
- **v09 graph (weight 0.4).** Three-view LDA kNN graph label propagation (Aruhi): team F features, clean statistics, and team F on silence-trimmed audio.
- **Post-processing.** Sinkhorn class balancing (0.5), then a 0.05 rank anchor toward `final_top5`, then the top-3 labels.

Both models are transductive: the graph spans training and test clips. So the propagation runs in the
inference notebook, and the artifacts are the training clips' features, the fitted encoders, the labels and
the `checked` flags.

## Test run (this machine, 18 CPUs)

| Notebook | Time | Notes |
|---|---|---|
| Training | 24 min | from raw audio; artifacts 615 MB (frame encodings 511 MB) |
| Inference | **9.0 min** | test features 2.2 min, v4ust bag 5.3 min, graph 1.5 min |

The inference output matches the submitted sub-v16 file on **98.6% of top-1 labels** (99.0% top-3 overlap).
It also matches the same recipe built earlier with `medhansh/run.py` on 99.1% of top-1 labels. The rest is
due to the frame encoders and features being re-fitted from raw audio: random GMM and k-means fits, and
library versions that differ from Prajeet's machine, where pk09a was made.

## Running

**Locally:** run from `notebooks/`, with the competition data in `<repo>/data` (git-ignored). Run the
training notebook, then the inference notebook. Outputs go to `<repo>/work/final/` (git-ignored).

**On Kaggle** (set up on Medhansh's account):

1. **`ml-project-p4-code`** (private dataset): this folder's code plus the team code it imports
   (`arena/featurize.py`, `arena/prep/featurize_trim.py`, `arena/agent_F/feats.py`, `arena/clean/extract.py`,
   `medhansh/p4/`, `medhansh/final/*.csv`).
2. **`p4-final-01-train`**: inputs are the competition data and the code dataset. **Save Version → Save & Run
   All** writes `/kaggle/working/artifacts/` as the notebook's output.
3. **`p4-final-02-inference`**: inputs are the competition data, the code dataset and the output of
   `p4-final-01-train`. Running it writes `/kaggle/working/submission.csv`.

The config cell finds the inputs under `/kaggle/input` by file name. It copies the code to
`/kaggle/working/repo`, because the team extractors write caches next to themselves. Kaggle's CPU notebooks
have 4 cores, so expect the runs to take several times longer than the table above.

Only allowed libraries are used (numpy, pandas, scipy, scikit-learn, librosa, soundfile, joblib), with no
external data and no pretrained models.
