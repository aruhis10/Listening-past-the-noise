# Medhansh's pipeline for ML Project 4 ("Listening Past the Noise")

**Final model notebooks:** `../notebooks/` (`01_train_final.ipynb` saves the training artifacts, and
`02_inference_final.ipynb` runs the same feature extraction on the test clips and writes `submission.csv`).
They reproduce sub-v16 (pk09a, public 0.87728) from raw audio. Training takes 24 min and inference 9.0 min on
18 CPUs, and the output matches the submitted file on 98.6% of top-1 labels. See `../notebooks/README.md`.

## Submissions

| Tag | File | Public LB |
|---|---|---|
| `sub-v10-2026-11-26` | `final/final_top5_uniform_bal0.5.csv` (four-view propagation, top-5 average) | **0.87025** |
| `sub-v11-2026-11-26` | `final/final_top8_uniform_bal0.5.csv` (decoupled six-view propagation, top-8 average) | 0.86954 |
| `sub-v12-2026-11-26` | `final/final_top13_uniform_bal0.5.csv` (equal average of the v10 + v11 members) | 0.86814 |
| `sub-v14-2026-11-27` | `final/lc_10fold_uniform_bal0.5.csv` (decoupled six-view propagation, 10-fold CV models averaged) | 0.86603 |
| `sub-v16-2026-11-27` | Prajeet's `submissions/sub_pk09a_bag9_graph.csv` (`prajeet/blend-fusion` 93b5150), submitted from my account | 0.87728 |
| `sub-v17-2026-11-27` | `final/sub_v17_notebook_inference.csv`: the output of `notebooks/02_inference_final.ipynb` (pk09a's recipe, from raw audio with `01_train_final.ipynb`'s artifacts). **Team's final submission.** | **0.87728** |

Tags follow Kaggle submission order. v13 and v15 are left for Prajeet's
`sub_pk07_pool14_blend.csv` (public 0.87236) and `sub_pk08g_seedbag_graph.csv` (0.87376), which
he submitted from his own account.

v16 is Prajeet's pk09a: his v4ust seed bag of 9 mixed 0.6 with the v09 graph at 0.4, with fixed
weights and 0.8874 out of fold. Prajeet could no longer submit, so on 27 Nov it went in from my
account. It scored 0.87728, the team's best (+0.0035 over pk08g), and moved group_21 to 4th on the
public leaderboard. The tag points at his commit 93b5150, which holds the file and
`src/run_full_bag.sh`.

v17 is the team's final Kaggle submission (27 Nov, 23:19 IST). It is the `submission.csv` written by the
final notebooks in `../notebooks/`, which follow the course's pre-deadline instructions. The training
notebook saves its artifacts, and the inference notebook uses the same feature-extraction code and is
timed. The notebooks rebuild pk09a's recipe from raw audio, matching v16 on 98.6% of top-1 labels, and
v17 scored the same public 0.87728. The training notebook also ran on Kaggle (`p4-final-01-train`, Save &
Run All, artifacts as its output).

Across the four submissions, better offline scores came with lower public scores:

| Submission | Offline class-balanced MAP@3 | Public LB |
|---|---|---|
| v10 | 0.874 | 0.87025 |
| v11 | 0.8825 | 0.86954 |
| v12 | 0.8837 | 0.86814 |
| v14 | 0.8891 (10-fold; the same model scores 0.8823 with 5 folds) | 0.86603 |

The public spread is 0.004. Each step is inside the public LB's sampling noise (about ±0.01),
and the models disagree on only 2–9% of clips. But four results in a row point the same way,
so offline gains measured on the 620 checked clips (which also guided the model choices)
should not be expected to carry over to the test set.

The top-8 model's offline gain (+0.0075 nested) did not show on the public LB (−0.0007).
That is within the public LB's sampling noise. The private LB, which is the rest of the test
set, decides the final ranking.

## Round 7: bigger seed bags and the patch-view graph on pk09a's recipe (no clear gain, not submitted)

pk09a (sub-v16, public 0.87728) is the team's final submission. The course instructions (§4)
say only the final Kaggle submission before the deadline is evaluated. A replacement therefore
has to be clearly better, because it cannot be undone.

I rebuilt pk09a's recipe on this machine with `tools/run_bag.py`. It runs v4ust with feature seeds
42 and 1–8, re-fitting the bag-of-frames codebook and Fisher-vector GMM for each seed, with folds
fixed at 42. Its test file (`tools/fixed_mix_sub.py`) matches pk09a on 99.0% of top-1 labels.

| Candidate (0.6 × bag + 0.4 × graph) | Class-balanced MAP@3 | vs 9-seed bag + v09 | Folds better |
|---|---|---|---|
| 1 seed + v09 graph | 0.8850 | −0.0035 | — |
| **9-seed bag + v09 graph (pk09a's recipe)** | **0.8884** | — | — |
| 9-seed bag + v09 graph with the patch view | 0.8910 | +0.0025 | 3 of 5 (2 equal) |
| 9-seed bag + average of the two graphs | 0.8893 | +0.0009 | 2 of 5 |
| 17-seed bag + v09 graph | 0.8885 | +0.0001 | 1 of 5 |
| 17-seed bag + v09 graph with the patch view | 0.8889 | +0.0005 | 2 of 5 |
| 9-seed bag with the patch view in every model + patch-view graph | 0.8893 | +0.0009 | 2 of 5 |

- **Seed bags:** bagging over feature seeds is the one clear effect. v4ust alone goes from 0.8773
  with 1 seed to 0.8885 with 9 seeds, better in 4 of 5 folds. Going past 9 seeds gains nothing more.
- **Patch-view graph:** its +0.0025 with 9 seeds falls to +0.0005 with 17 seeds, so most of it is
  noise.
- **Decision:** none passes the rule (+0.005, 4 of 5 folds, P ≥ 0.9). The best one changes only
  1.4% of pk09a's top-1 labels, so none was submitted.

## Round 6: patch features, other model families, full balancing (no gain, not submitted)

The target is Prajeet's pk08g (public 0.87376): a v4ust seed bag mixed 0.6 with Aruhi's v09 graph
at 0.4. The rule was fixed before running. A candidate must beat that recipe on the same folds
by at least +0.005 class-balanced MAP@3 out of fold, win in at least 4 of 5 folds, and reach
P(better) ≥ 0.9 in a paired bootstrap (`tools/fold_compare.py`). External datasets and
pretrained models are not allowed (CONTEST.md §6), so this round uses only the competition audio
and the allowed libraries.

**Spherical k-means patch features** (`tools/skm_features.py`). This is the unsupervised feature
learning of Dieleman & Schrauwen (2013), Stowell & Plumbley (2014) and Salamon & Bello (2015):

- 40-band log-mel, cut into 8-frame patches (about 190 ms).
- PCA whitening keeps 89 of 320 dims (99% of the variance).
- 1,024 centroids are learned without labels from 218k patches of training clips.
- Triangle activations are pooled by mean and 95th percentile, giving 2,048 numbers per clip.
- All 7,196 clips take 2.3 minutes.

| Candidate (pk08g recipe: 0.6 × model + 0.4 × graph) | Class-balanced MAP@3 | vs base | Folds better | P(better) |
|---|---|---|---|---|
| base: v4ust + v09 graph (my runs) | 0.8850 | — | — | — |
| v4ust + v09 graph with the patch view (`cache/v09K`) | 0.8855 | +0.0005 | 3 of 5 | 0.59 |
| v4ust with the patch view + v09 graph | 0.8825 | −0.0024 | 2 of 5 | 0.19 |
| both with the patch view | 0.8843 | −0.0006 | 4 of 5 | 0.42 |

On its own, the patch view helps each component:

- As a fifth view, it lifts v4ust from 0.8773 to 0.8823.
- As a fourth view, it lifts the v09 graph from 0.8560 to 0.8633 (`tools/pk_graph_oof.py --add-view K=...`).

In the mix the gain disappears, which suggests the mix already carries that information.

**Other model families in the mix** (`tools/mix3_nested.py`). The weight is chosen from 0–0.3 on 4
folds and scored on the 5th:

| Added model | Alone | Nested change vs the mix |
|---|---|---|
| LogReg on our features + Fisher vectors | 0.8336 | −0.0022 (0 of 5 folds better) |
| LogReg on our features + Fisher vectors + patch features | 0.8323 | −0.0002 (2 of 5) |
| Multi-view LDA-kNN | 0.8555 | 0 (weight 0 in every fold) |
| LDA-kNN on team F | 0.8183 | −0.0025 |

**Full class balancing.** This was simulated on test-sized resamples of the checked clips with
pk08g's mix:

- Sinkhorn strength 1 instead of 0.5 gains +0.003 if the test set is exactly balanced.
- It gains +0.002 if the test counts are multinomial around uniform.
- It loses 0.0015 if the test set is mildly unbalanced.
- Hard top-1 quotas lose 0.012–0.023 unless the balance is exact.

**Seeds.** With the features fixed, five model seeds give identical scores. This uses the new
`run.py --feature-seed 42 --fold-seed 42` options; both default to `--seed`, so earlier runs are
unchanged. The seed-to-seed spread in Prajeet's bags therefore comes from re-fitting the
bag-of-frames codebook and the Fisher-vector GMM.

Nothing from this round passed the rule, so none of it was submitted. Prajeet's pk09a was
submitted afterwards (sub-v16, public 0.87728; see Submissions).

## Round 5: adding my models to Prajeet's pk07 blend (no gain, not submitted)

Prajeet's pk07 (`prajeet/blend-fusion`, public 0.87236, the team's best) picks blend weights
by greedy selection over 14 models scored on identical folds. The weights are chosen on 4
folds and scored on the 5th. The pool is the 5 final_top5 members, 8 of my six-view-era
models and Aruhi's v09 graph.

I rebuilt the v09 graph from his branch in a separate checkout, leaving the branch unchanged:

- `tools/pk_graph_inputs.py` writes the F and T views from my agent-F caches.
- The team's `arena/clean/extract.py --pad zero` and `arena/graph/build_C.py` make the C view.
- `tools/pk_graph_oof.py` runs `arena/graph/lp.py` with the v09 settings on run.py's folds.

The rebuild matches his: out of fold 0.8513 plain and 0.8560 class-balanced, the same as his
notes. Its test top-1 equals `sub_pk00_graph3view_rebuild.csv` on 99.9% of clips.

`tools/pool_blend.py` runs his procedure on two pools on the same folds. It compares them
fold by fold and with a paired bootstrap over clips. The rule was fixed before running: a
bigger pool must win in at least 4 of 5 folds, with P(better) ≥ 0.9 and a mean gain of at
least +0.003.

| Pool | Nested class-balanced MAP@3 | vs pk07's pool | Folds better | P(better) |
|---|---|---|---|---|
| pk07's 14 members (my runs of them) | 0.8824 | — | — | — |
| + all 28 other 5-fold models scoring ≥ 0.86 out of fold | 0.8802 | −0.0021 | 2 of 5 | 0.32 |
| + 3 new ideas (checked weight 3, recording-chain view, LP↔LDA loop) | 0.8813 | −0.0010 | 2 of 5 | 0.40 |

Both bigger pools fail, so neither was submitted. With more members, greedy selection fits
the 4 training folds better (in-sample up to 0.894) but does worse on the held-out fold. The
blend is saturated, and pk07 stays the team's best candidate.

Prajeet found the same independently (his pk08 notes: greedy over a bigger pool, nested 0.8796
and 0.8778). He then averaged v4ust over 5 to 9 seeds with no fitted weights (his pk08 and
pk09 files): 0.8860–0.8871 out of fold alone, 0.8874–0.8891 mixed 0.6/0.4 with the v09 graph.
My output files from this round are named `r5_*` so they don't clash with his pk numbers.

My runs of pk07's members score 0.003–0.0125 higher out of fold than Prajeet's re-runs with
the same settings (v4u: 0.8775 vs 0.8650). The cause is probably different feature caches or
library versions. So my pk07-pool score (0.8824) and his (0.8795) are not directly comparable.

## Round 4: deep dive (none beat the six-view decoupled model's 0.8823)

| Idea | Class-balanced MAP@3 | Verdict |
|---|---|---|
| LDA directions weighted by eigenvalue^p (p = 0.25 / 0.5 / 1) | 0.867 / 0.852 / 0.789 | hurts |
| Keep only the top 25 LDA directions per view | 0.865 | hurts |
| EM loop: graph-neighbour posteriors refit the LDA (1 / 2 rounds) | 0.875 / 0.875 | slightly worse; adds diversity in a blend |
| Only checked clips as seeds, noisy clips unlabelled (alpha 0.5 / 0.8 / 0.95) | 0.844 / 0.864 / 0.861 | hurts |
| Recording-chain fingerprint view (`p4/features_chain.py`, 22 dims) | 0.8826 | neutral |
| Class mapping with the full noise matrix (`--strategy classmap`) | 0.842–0.850 | hurts |
| Second-stage LogReg / RBF-SVM / LightGBM on the six-view embedding | ~0.82–0.84 / ~0.81–0.84 / ~0.70 per fold | hurts |

Notes on three of these:

- **Recording-chain fingerprints:** 22 numbers on DC offset, 8-bit quantisation, band-limit
  cutoffs, digital-silence padding and noise floor. On their own they give 34% 1-NN label
  agreement among checked clips, against about 2–5% by chance (72% when the neighbour is
  checked), yet add nothing as a seventh view.
- **Class mapping:** EM suggests systematic noise (e.g. noisy "C08" is about 61% C38). But the
  noise matrix is estimated against a weak verified-only model, so confusable classes look like
  label noise. The class-precision weights use only its diagonal and stay robust.
- **No near-duplicates.** Test-to-train nearest-neighbour similarity matches train-to-train
  (p99 about 0.95, none above 0.98).

Submitted as sub-v14 (public LB 0.86603): `final/lc_10fold_uniform_bal0.5.csv`. It is the
six-view decoupled model run with 10-fold CV: class-balanced 0.8891 and plain 0.8825 on the 620 checked clips,
with test predictions averaged over 10 models each trained on 90% of them. It agrees with
sub-v10 on 91% of top-1 labels and with sub-v11 on 95%.

## Round 3: ideas tested after sub-v11 (none beat `final_top8`)

All results use the same 5-fold CV on the checked clips. Class-balanced MAP@3 is compared with
the six-view decoupled model at 0.8823, or the four-view one at 0.8775.

| Idea | Result | Verdict |
|---|---|---|
| Kernel Fisher discriminant (RBF Nyström + LDA per view) | too slow to finish (~4 min per fold per model); fold 0 0.837 | not usable in time |
| Constant-Q spectrum + pitch view (`p4/features_cqt.py`, 367 dims) | 4 views + CQT 0.868; 6 views + CQT 0.875 | hurts |
| Graph-based seed cleaning (neighbour agreement) | 0.866 | hurts |
| One kNN graph per view, averaged | 0.871 / 0.876 (k=15) alone; ensemble with the base 0.8855 | adds only diversity |
| LogReg prior on every node | 0.863 (mu 0.5), 0.853 (mu 2) | hurts |
| Merged pool, nested top-8 | 0.8791 vs 0.8795 for `final_top8` | no gain |

Diagnostics:

- **Clip length is not the bottleneck.** Checked and test clips have the same duration mix
  (median 3.8 s; 23% vs 22% over 8 s). Clips under 1.5 s score 0.897 and over 12 s score 0.848.
- **Learning curve** (6-view model): 3-fold 0.8799, 5-fold 0.8823, 10-fold 0.8891.
- **A full-data refit is not reliably better than the 5-fold average.** On the team's 186
  holdout clips, with models trained on the other 434: 6-view 0.8828 → 0.8814, 4-view
  0.8608 → 0.8679. The full fit agrees with the 5-fold average on 98% of top-1 test labels.
- **Paired bootstrap, `final_top8` vs `final_top5`** on the checked out-of-fold clips: +0.0088
  (95% CI −0.0006..+0.0185), P(better) 0.97. The two disagree on only 6.8% of clips, so their
  public LB gap (−0.0007) is within noise.

## Update: `final_top8` (decoupled seeds + trimmed-audio view)

Three changes on top of `final_top5`, each measured with the same CV:

1. **Decoupled LDA and seed weights** (`lda_weights=uniform`, `--strategy classrel`).
   - Every row counts equally when fitting the LDA, since noisy rows still describe the
     classes' sound.
   - Propagation seeds are weighted by class label precision.
   - Four views: 0.873 → 0.878 uniform MAP@3. Six views: 0.868 → 0.880.
2. **Fifth and sixth views: the team's F features on silence-trimmed audio**, split into its
   clip block and its frame blocks. These come from the team's `arena/prep/featurize_trim.py`
   via `tools/team_features.py`. They help together with decoupling or self-training.
3. **Leak-free transductive self-training** (`self_train=1`).
   - The most confident validation and test predictions (50%, balanced per class) refit the
     LDA views and become extra seeds.
   - No query labels are used.
   - Gains are small: +0.0015 to +0.011 depending on the model.

Rejected: Fisher vectors on the team's frames as an extra view (0.868, worse), finer view
splits, sharper seed weights (precision²), and stacking or GBDTs (see below).

`final_top8` is an equal-weight average of the 8 best variants.

| Measure | Score |
|---|---|
| Uniform MAP@3, in-sample | 0.8825 |
| Uniform MAP@3, nested 10×2 estimate of the top-8 procedure | **0.8795 ± 0.003** |
| Plain MAP@3 | 0.8715 |
| Team's 186-clip holdout | 0.884 |

The same estimate for `final_top5` was 0.872, and it scored 0.87025 on the public LB.

## Previous candidate: `final/final_top5_uniform_bal0.5.csv`

The final model is an equal-weight average of five **four-view label-propagation** models,
with predictions submitted under a uniform prior and partial Sinkhorn class balancing
(strength 0.5).

**Model:**
- **Four views**, each with its own weighted LDA:
  1. our clip features plus bag-of-frames (1,108)
  2. Fisher vectors (2,560)
  3. the team's clip statistics (590)
  4. the team's frame blocks D/MOD/MF40/TEMP/HP (616)
- **Graph:** the four embeddings are L2-normalised and concatenated, giving a cosine kNN
  graph (k = 25) over train, validation and test clips.
- **Propagation:** label propagation with alpha 0.5.
- **Seeds:** all labels at full weight; one of the five members uses class-precision weights.

**Scores** (MAP@3 on the 620 checked clips; uniform = class-balanced):

| | Uniform | Plain | Team holdout (186) |
|---|---|---|---|
| Four-view propagation, single model | 0.873 | 0.867 | — |
| `final_top5` in-sample | 0.874 | 0.870 | 0.866 |
| `final_top5`, honest nested estimate (top-5 procedure) | **0.872** | — | — |

Our features alone scored 0.830; the team's best (v06) scores 0.853 on the same holdout.

**Balancing:** strength 0.5 adds +0.007/+0.008 if the test set is balanced, and +0.003 if it
is mildly unbalanced (`tools/balance_check.py`). The `final/` folder also holds the
unbalanced (`bal0`) and fully balanced (`bal1`) variants.

**Rebuild:**

```powershell
# from medhansh/, with ..\data and the team features (see tools/team_features.py)
.venv\Scripts\python.exe -I run.py --data ..\data --strategy noisy --fv 32 --extra cache\teamF.joblib --extra-mode append --models "ldaprop2.v4,ldaprop2.v4a7" --param 'ldaprop2.v4:split=(1108,3668,4258)' --param 'ldaprop2.v4a7:split=(1108,3668,4258)' --param ldaprop2.v4a7:alpha=0.7 --tag multiview_noisy
.venv\Scripts\python.exe -I run.py --data ..\data --strategy noisy --fv 32 --extra cache\teamF.joblib --extra-mode append --models "ldaprop2.fvsplit,ldaprop2.v4k35" --param 'ldaprop2.fvsplit:split=(1108,2388,3668,4258)' --param 'ldaprop2.v4k35:split=(1108,3668,4258)' --param ldaprop2.v4k35:n_neighbors=35 --tag multiview_sweep
.venv\Scripts\python.exe -I run.py --data ..\data --strategy classrel --w-checked 1 --fv 32 --extra cache\teamF.joblib --extra-mode append --models ldaprop2.v4 --param 'ldaprop2.v4:split=(1108,3668,4258)' --tag multiview_classrel
.venv\Scripts\python.exe -I tools\blend.py --tags multiview_noisy multiview_sweep multiview_classrel --objective uniform --out final_top5 --equal multiview_noisy:ldaprop2.v4 multiview_noisy:ldaprop2.v4a7 multiview_sweep:ldaprop2.v4k35 multiview_sweep:ldaprop2.fvsplit multiview_classrel:ldaprop2.v4
.venv\Scripts\python.exe -I tools\make_submissions.py --tag final_top5 --data ..\data --strengths 0 0.5 1
```

**Weakest classes** (`results/final_top5_per_class.csv`): C34 0.48, C26 0.50, C39 0.60, C04 0.63
and C08 0.63.

**Top confusions:** C05→C11, C26→C19, C37→C17, C38→C20 and C08→C16.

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

## Combining feature sets (biggest single-model gain)

The two feature sets combine much better as two separate views than as one
concatenated input:

- `tools/team_features.py` computes the team's agent-F features (CLIP 590, D 323,
  MOD 160, MF40 100, TEMP 20, HP 13) with the team's own `arena/featurize.py` and
  `arena/agent_F/feats.py`. They are used through `run.py --extra`.
- `ldaprop2` and `ldaknn2` fit **one weighted LDA per feature view** (ours | team F),
  L2-normalise each embedding and concatenate them. The graph's cosine similarity is then
  the average over the two views.
- A single LDA over all ~2,300 concatenated columns over-fits, as appending Fisher vectors
  showed.
- **Fisher vectors** (`--fv 32`, GMM over MFCC+delta frames, 2,560 dims) help LogReg but not
  the LDA models.

| Run | Features | Model | Uniform MAP@3 |
|---|---|---|---|
| `noisy_mix` | ours | propagation (k=25) | 0.830 |
| `teamF_noisy` | team F | propagation (k=25) | 0.833 |
| `twoview_noisy` | ours + team F (two views) | two-view propagation (k=25) | 0.842 |
| `threeview_noisy` | ours \| Fisher vectors \| team F | three-view propagation | 0.862 |
| **`multiview_noisy`** | **ours \| Fisher vectors \| team clip stats \| team frame blocks** | **four-view propagation** | **0.873** |
| `multiview_sweep` | five or six views (finer splits) | multi-view propagation | 0.857–0.869 |
| `noisy_mix` | ours | LogReg C 0.02 | 0.801 |
| `noisy_fv` | ours + Fisher vectors | LogReg C 0.02 | 0.819 |
| `classrel_fv_lr` | ours + Fisher vectors, class-precision weights | LogReg C 0.05 | 0.829 |

## Key finding: the test set looks class-balanced

`tools/test_prior.py` compares the test set's mean predicted class distribution
with what the model would produce under each candidate class mix. It is calibrated
on the checked out-of-fold rows, whose mix is known.

| If the test mix were… | L1 to the actual estimate | Correlation |
|---|---|---|
| **uniform** | **0.24** | **0.48–0.52** |
| training label mix | 0.34 | 0.28–0.31 |
| checked mix | 0.37–0.38 | 0.14–0.17 |

The estimated share of the 7 rare classes in the test set is 0.171, exactly the uniform
value. They make up 45% of the checked set and 8% of the training labels.

So:

- **Models are selected on the class-balanced (`uniform`) MAP@3**, with checked rows
  weighted by 1/count.
- **Test predictions use a uniform prior.** On balanced rows that is worth +0.011 over the
  training-mix prior and +0.015 over the checked-mix prior. The checked-mix prior is what
  models trained mostly on checked clips effectively use.
- **Optional Sinkhorn class balancing** (`tools/make_submissions.py`):
  - +0.012 if the test is exactly balanced, +0.003 if its class counts are random draws
    from a uniform mix.
  - −0.02 if it is clearly unbalanced (`tools/balance_check.py`).
  - `tools/balance_evidence.py` does not settle which case applies, so strength 0.5 is the hedge.

## Honest blend estimate

The greedy blend overfits the 620 checked clips when scored in-sample.
`tools/nested_select.py` fits on one half and scores the other (5 × 2 repeats):

| Procedure | Nested uniform MAP@3 |
|---|---|
| single best model | 0.820 |
| equal average of top-3/5/8 | 0.829–0.830 |
| **greedy blend** | **0.836 ± 0.006** |

The full-data greedy blend (`blend_u10`) is therefore expected around 0.84 uniform MAP@3.
Its in-sample 0.854, and 0.874 on the team's 186-clip holdout, are optimistic.

## Results so far (5-fold CV on the 620 checked clips, MAP@3)

| Run | Strategy | Models | Plain | Uniform | Trainmix |
|---|---|---|---|---|---|
| `noisy_lin` | all rows, weight 1 | LogReg + LDA-kNN | 0.814 | 0.819 | 0.823 |
| `w005_lin` | team-style, noisy weight 0.05 | LogReg + LDA-kNN | 0.802 | 0.814 | 0.831 |
| `em_lin` | EM soft labels (init: given labels) | LogReg + LDA-kNN | 0.807 | 0.818 | 0.829 |
| `emchk_lin` | EM soft labels (init: verified-only model) | LogReg + LDA-kNN | 0.779 | 0.775 | 0.806 |
| `classrel_lin` | class-precision weights | LogReg + LDA-kNN | 0.813 | 0.823 | 0.832 |
| `classrel_prop` | class-precision weights | LDA label propagation (alpha 0.5) | 0.821 | 0.826 | 0.833 |
| `prop_sweep` | class-precision weights | propagation, alpha 0.5, k=25 | 0.822 | 0.830 | 0.836 |
| `noisy_mix` | all rows, weight 1 | propagation (k=25) + LDA-kNN (temp 20) + LogReg (C 0.02) | 0.834 | 0.840 | 0.845 |
| `classrel_dom` | class precision + covariate-shift weights | same three | 0.807 | 0.821 | 0.822 |
| `blend_u10` | greedy blend of 10 runs (uniform objective) | — | 0.843 | 0.854* | 0.854* |

\* in-sample; see the honest estimate above.

On the team's 186-clip referee holdout (plain MAP@3, same rows as the team's holdout column):
propagation alone scores 0.851–0.855, and `blend_u10` 0.874 in-sample. The team's best is
v06 at 0.853, then F at 0.846 and v07 at 0.844 (`tools/compare_holdout.py`).

Tree models were slow and weak on these features: ExtraTrees reached 0.708 on the first fold,
and LightGBM with 41 classes was stopped. Covariate-shift weighting hurt.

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
