# Critique: project4 "Listening Past the Noise", state on 25 Nov 2026

All numbers come from the saved OOF matrices (`arena/oof/*.npy`, 434 verified sandbox clips, kit folds) and from clip durations. I trained no models. The scripts and their raw outputs are `arena/critic/analyze{,2,3,4}.py` and `*_out.txt`.
"trainmix" is the team's prior-corrected metric. "uniform" re-weights the eval clips to a flat class mix.
"v02" and "v03" are the log-blends rebuilt on OOF with the same weights as the submissions.

## TL;DR
- **Most of the recent work is below the noise floor.** With a 20–30% public LB, the SD of the score difference between v02 and v03 is about **0.005–0.006**, and each score on its own has an SD of **0.013–0.017**.
  - Ranks #2–#6 (0.870 to 0.836) fall within about 2 SD of each other. The private LB will re-shuffle them.
  - Blend-weight tuning, and agents S and W, produced changes of ±0.003. That is invisible on both the LB and offline (paired OOF SD 0.006–0.009).
- **v02 = v03 = 0.8477 is suspicious.** Under the OOF error model, the chance of an exact 4-dp tie between two files whose top-1 differs on 7.6% of clips is **0.3–2%**.
  - Check with `kaggle competitions submissions -c project4` (look at fileName and date) and md5 the uploaded CSV before reading anything into the tie.
- **The largest unresolved uncertainty is the test class mix, not the model.** The same OOF predictions score 0.805 / 0.828 / 0.867 (v02) depending on whether the test mix is assumed verified, uniform or train-like. That 0.06 spread is 5x every modelling gain since agent D (+0.012).
- **Label-shift adjustment at inference is not a free win.** I measured it:
  - A fixed prior correction trades about −0.04 plain for +0.006 trainmix.
  - Saerens EM is between −0.01 and −0.09 unless the probabilities are recalibrated first, and even then only +0.002.
  - No-go.
- **A real error source was missed: duration covariate shift between noisy and verified rows.**
  - Verified clips are on average 1.4x shorter than noisy clips, and 10 classes have a gap above 2x.
  - Test is short as well (median 3.8 s).
  - F's MAP@3 drops from 0.834 to 0.761 on verified clips whose duration is atypical of their class's noisy rows. The worst class, C35 (MAP 0.19), has a noisy-row median of 16.6 s against 4.1 s for its verified rows.
- **Recommendation:** one cheap diagnostic (duration-feature ablation), then at most one modelling bet: crop augmentation that matches test-like durations and multiplies the clean rows. Make it the final submission only if it clears the offline gate in §5; otherwise make v03 (or v02) the last submission. The course grade is probably better served by the error-analysis story (§6) than by the last 0.01 on the LB.

---

## 1. Over-doing: effort that cannot move the score

**LB-noise estimate.** This is a bootstrap of per-clip OOF score differences between v03 and v02. The OOF top-1 disagreement is 6.2%, against 7.6% on test, so these figures are slightly optimistic.

| public fraction (n) | SD(score of one sub) | SD(v03 − v02) | P(exact 4-dp tie) |
|---|---|---|---|
| 10% (159) | ~0.023 | 0.0098 | 2.2% |
| 20% (318) | 0.0165 | 0.0062 | 0.7% |
| 30% (477) | 0.0126 | 0.0047 | 0.3% |
| 50% (796) | 0.0082 | 0.0031 | <0.1% |

FSDKaggle2018, which this data clearly comes from (41 classes, 1.6k verified test clips, 0.3–30 s), used a 19% public split. If the course kept that split, the public LB has about 300 clips.

- **Blend-weight tuning.** In the B/A/F log-blend family, the top 5 weight vectors sit within 0.003 of each other on the (plain+trainmix)/2 objective, and every vector with wF ≥ 0.4 lies between 0.829 and 0.841.
  - On OOF, v03 − v02 = +0.012 ± 0.006 plain and −0.003 ± 0.006 trainmix. At the LB's apparent mix, the expected difference is about +0.005, which is below the LB SD of the difference. The two submissions were never distinguishable.
  - Weights were also tuned on the same OOF that reports them, so v03's 0.817 / 0.864 is optimistic by a few thousandths.
- **Parallel agents rediscovering one model.**
  - D, F, S and W all start from D's 913 features plus LR + LDA-kNN. Their per-clip MAP correlations are 0.85–0.94.
  - S − F = −0.003 ± 0.008 plain. W − D = +0.002.
  - Only two real representation changes moved anything. D's frame stats were worth about +0.03. F's spectro-temporal blocks were +0.012 ± 0.008 plain and +0.018 ± 0.011 trainmix, about 1.5 SD.
  - B and A matter mainly as prior hedges (see §2a), not as better representations.
- **The holdout (186 clips) cannot rank anything.** The 95% CI is ±0.045. F's holdout 0.846 against v03's 0.832 means nothing, and neither does v01 0.831 against v02 0.827.
- **Five-submission days spent on near-identical blends.** v01, v02 and v03 are all members of one family. Submissions are worth more as (a) a baseline LB point for the course story and (b) one genuinely different candidate.

## 2. Under-doing: evaluated, not assumed

**a) Class-prior / label-shift adjustment.** The models carry a verified-heavy prior:
- With verified weight 1 and unverified weight 0.03–0.05, F's effective training prior gives the 7 heavily verified classes about 4.6% each. Their share in the full train set is 0.55–1.4%.
- The ratio π_train/π_eff is 0.12–0.29 for those 7 classes and about 1.5–1.7 for big classes such as C21 and C01.

What adjusting that prior does on OOF:

| | plain | trainmix | uniform |
|---|---|---|---|
| F | 0.814 | 0.847 | 0.821 |
| F, p·(π_train/π_eff)^0.5 | 0.774 | 0.852 | 0.811 |
| F, → uniform, a=0.25 | 0.812 | 0.847 | 0.823 |
| v03 | 0.817 | 0.864 | 0.833 |
| v03, → train^0.5 | 0.762 | 0.870 | 0.817 |

- The trainmix gain for F at a=0.5 is +0.0055 ± 0.006 (P > 0 = 0.82). It costs 0.04 under the verified mix.
- Saerens EM on 30 resamples of 1,592 clips drawn at the train mix:
  - on raw probabilities: −0.05 to −0.09
  - with temperature scaling (T=0.5) and a mean-prediction source prior: +0.002
  - This matches Alexandari et al.: EM needs bias-corrected calibration.
- **Verdict: no-go.** The test mix is unknown, and the gain only shows up under the most extreme mix assumption.

A side finding: much of the blends' trainmix advantage over F (+0.017 ± 0.009) is prior hedging. B (w_unv 0.1) and A (0.3) carry more of the noisy-label class mix. Part of the "gain from blending representations" is therefore really a prior choice. Say so in the report.

**Also: the "train mix" is built from noisy given labels.** About 50% of them are wrong, and the errors are diffuse, so the true class mix is flatter than the given-label mix. The test mix most plausibly lies between train-mix and uniform. That fits the LB landing between plain and prior-corrected (v02: 0.805 / 0.828 uniform / 0.867, LB 0.848).

**b) Error analysis.** It has been done only at the aggregate level. Here is what the OOF shows for F:
- **Weakest classes:** C35 0.19, C39 0.51, C34 0.55, C32 0.60, C08 0.60, C26 0.62, C29 0.64. Six classes are at 1.00.
- **Errors are diffuse:** 114 top-1 errors spread over 86 distinct (true, pred) pairs. The largest are C08→C16, C03→C27 and C05→C26 (4 each). There is no confusable pair big enough to target.
- **Ceiling of the current models:** top-3 coverage is 0.908. All six models miss 4.8% of clips entirely. The oracle best-of-6 is 0.878, against 0.817 for the best blend.
- **By duration:** 16–40 s clips are the weakest bin (0.75, n=28). Shorter bins sit at 0.80–0.86. The test set is short, which helps us.
- **Calibration:** F is under-confident in the 0.55–0.85 confidence range (conf 0.64 → accuracy 0.84). T=0.7 minimises the weighted NLL. This does not matter for a single model's ranking, but it does matter for log-blending and any prior or EM step.
- **New: duration shift between noisy and clean rows.**
  - Mean log-duration is 1.59 for noisy rows and 1.27 for verified rows.
  - The per-class gap between verified and noisy rows is 0.47 in log-duration at the median and 1.64 at the maximum (C30, about 5x). Ten classes have a gap above 2x.
  - C35: noisy median 16.6 s, verified 4.1 s. C32: noisy 4.5 s, verified 21 s. C08: noisy 9.9 s, verified 1.8 s.
  - F's MAP@3 by |z| of a verified clip's log-duration within its class's noisy rows: 0.834 (|z|<0.5), 0.828, 0.795, 0.780, 0.761 (|z|>2).
  - The models learn class↔duration associations mostly from the noisy rows, which carry about 36% of LR's weight, plus the 590 clip stats and the length features. Those associations do not transfer to the clean or test distribution.
  - **This is a features-vs-labels issue nobody tested.**

**c) Data augmentation from competition audio only.**
- **Compliance:** time-shift, crop, gain, pitch shift, time-stretch and within-class mixing of training clips, plus TTA over crops of test clips, use no external data, no pretrained model and no hearing-based labels. The allowed libraries cover them (librosa and numpy). They are compliant. Confirm with the TA in one line if you want to be safe.
- **Value:**
  - Gain is mostly redundant, because the features are loudness-normalised.
  - Pitch shift by ±1–2 mel bins and time-stretch can be done directly on the frame arrays, which makes them cheap. Their value for shallow models is unproven: Salamon & Bello found that augmentation helps CNNs much more than shallow dictionary models.
  - **Duration-matched random crops are the one augmentation with a mechanism behind it here:**
    1. They multiply the scarcest asset, clean rows (7 per class for 34 classes).
    2. They pull the training duration distribution towards the test distribution, which attacks the shift in 2b.
  - Within-class mixing of noisy rows mixes in wrong labels. Skip it.
- **Never tried.** W's windows are the nearest relative, but W windowed *all* rows with inherited noisy labels at a fixed 3 s and dropped the clip-level features. That is a different experiment.

**d) Feature resolution.**
- Only one front end was ever used: n_fft 2048, hop 512, 128 mel bands, fmin 0, fmax 11.025 kHz, log power.
- PCEN (Lostanlen et al.) suppresses stationary background and might help diffuse noise. Its parameters are class-dependent, and re-extraction plus re-caching for 7.2k clips across all agents costs hours.
- Not worth it before the deadline. List it as future work.

**e) Clean versus noisy rows.**
- **Done:** global down-weighting, which is good, and cleaning driven by the model itself, which hurt consistently. The explanation is correct: at 74% top-1, the "suspect" rows are mostly hard examples whose labels are right.
- **Not done:**
  - (i) A clean-only kNN in F's LDA space (LDA fitted on all rows, neighbours from verified rows only) as a diversity member.
  - (ii) Per-class noisy weights estimated from verified/noisy agreement. Agreement ranges from 0.04 for C24 to 0.84 for C15 (EDA), so a single global w=0.05 is clearly too high for some classes and too low for others.
  - (iii) Weight noisy rows by duration similarity to the clean or test rows. This combines with 2b.
- (ii) and (iii) are cheap: only the weight vector changes.

**f) Tuning F instead of blending.**
- F's LR C, w_unv, k, T and LDA shrinkage were only lightly swept. C=0.05 against 0.1 made no difference, and the best kNN setting was k=100, T=0.1.
- F alone scores 0.830 on the objective against 0.841 for the best blend. The gap is mostly the prior hedge described in 2a, so a "tuned F" will not close it unless the prior hedge is tuned explicitly.
- Low expected value. Skip it.

**g) Evaluation-protocol flaws.**
1. **The test-mix assumption decides the ranking.** The objective, (plain+trainmix)/2, is an arbitrary midpoint. Report all three mixes and prefer models that do not lose on any of them.
2. The effective sample size of the trainmix-weighted metric is 236 of 434. Paired SDs are 0.006 plain and 0.009 trainmix, and the OOF score of a single model has SD about 0.016.
3. Blend weights are selected and scored on the same OOF. Use nested selection or a ±0.003 haircut.
4. The trainmix weights use noisy given labels (see 2a).
5. The prior-corrected metric down-weights the 7 small classes to about 0.12x. Those are exactly the classes where the model over-predicts, because of its verified-heavy prior, so the two effects interact.

## 3. Diagnosis of the ceiling (about 0.81 plain / 0.85 LB)

In order of weight:
1. **Labels and clean-data scarcity, including covariate shift in the noisy rows.**
   - 34 classes have only 7 verified clips in the sandbox (10 in full train).
   - Noisy rows help only at w≈0.05, which is roughly 250 clean-equivalent rows, and they are also distributed differently: longer, with different class↔duration links.
   - Every attempt at model-based cleaning failed.
   - This is the binding constraint.
2. **The evaluation cannot resolve the remaining gains.**
   - Assumptions about the test mix move scores by 0.06. Paired SDs are 0.006–0.009 offline and about 0.006 on the LB.
   - Gains below about 0.01 cannot be confirmed.
3. **Representation.**
   - Top-3 coverage is 0.91. 4.8% of clips are missed by every model. The models are highly correlated (oracle 0.878).
   - The only Round-2 component with a clear gain was a representation change (F).
   - A further representation gain is possible but expensive and uncertain.
4. **Classifier.** Not the bottleneck. GBDT, SVM and RBF models were all at or below LR + kNN.

## 4. Recommended approach, ranked

**R1 (recommended). A 10-minute diagnostic, then duration-matched crop augmentation for F.**
- **Step 0, diagnostic.** Run F's 5-fold OOF with the duration and length features removed or shrunk:
  - `duration`/log-duration in CLIP, `log(T)` in the D block, and absolute-time TEMP features such as attack and decay in seconds.
  - Either drop them, or scale them by 0.3 after standardising.
  - If plain or trainmix rises by ≥0.005, adopt it. That already confirms the shift hypothesis.
- **Step 1, recipe.** Inside `fit()`, using training-fold clips only:
  - For each verified clip ≥ 2 s, make 3 random crops. Sample the crop length from the empirical test-duration distribution, truncated to between 50% and 100% of the clip, so the event is likely kept. Give each crop weight 1/3, so a clip's total weight stays at 1. Run a second arm with weight 1 per crop.
  - For noisy clips > 8 s, make 1 crop each at the noisy weight.
  - Compute the 590 clip stats with `arena/featurize.py`'s function, and the frame blocks from the cropped frame arrays: crop the frames npy at hop 512 and re-run only the CLIP stats from cropped audio.
  - Optional: TTA, averaging the probabilities of the full clip and two crops of each test clip longer than 6 s.
- **Control arm.** Same pipeline, no crops, verified weight ×3. This separates "more clean weight" from "new information".
- **Expected gain:** +0.005 to +0.015 plain, likely more on long or atypical classes. Augmentation is known to help shallow models less, and the copies are correlated.
- **Cost:** about 1,300 verified crops plus about 1,600 noisy crops. Featurising takes about 10 min on 2 jobs. Five folds at F's 30–150 s per fold come to 15–25 min per arm, so about 1.5 h for 2 arms plus the diagnostic.
- **Risk:** medium. Crops can cut the event away for transient classes, which is why crops are ≥ 50% of the clip. Leakage is possible if crops are made outside the fold.
- **Validation:** the kit's 5 folds, reporting plain, trainmix and uniform, plus a paired bootstrap against F. If it passes the gate, swap the F member of v03 and re-use the v03 weights. Do **not** re-tune the weights.

**R2. Per-class and duration-aware noisy-row weights (cheap; only the weight vector changes).**
- Set the per-class weight to w_c ∝ agreement_c, using EDA's verified-model agreement and capped between 0.02 and 0.15. Multiply by a duration-similarity kernel exp(−z²/2) against the verified rows of that class.
- **Expected gain:** 0 to +0.01.
- **Cost:** about 25 min for one OOF run.
- **Risk:** low.
- It is close to the agreement reweighting that already failed for F. The difference is that this version is estimated per class from clean data instead of per row from the model, and that may matter.

**R3 (not recommended now). Prior or EM adjustment, or PCEN re-featurisation.** §2a shows that the prior adjustment is a bet on the test mix, not an improvement. PCEN costs hours and its outcome is uncertain.

## 5. Go/no-go threshold for a new submission

- **Offline gate, against v03 on the same folds:**
  - Δplain ≥ **+0.010**, which is about 1.7 paired SD.
  - Δtrainmix ≥ **−0.003**.
  - Δuniform ≥ 0.
  - At most 2–3 configurations tried, so the gate is not passed by selection.
- **Do not use the public LB to decide between candidates.** Any public difference below about **0.012** (2 SD at 20–30% public) carries no information. A higher public score for a candidate that failed the gate is not a reason to keep it.
- **Last-submission rule (course §7.6).** Only the last submission counts. The final upload before 26 Nov 18:30 UTC must therefore be either the gated candidate or a re-upload of v03 (or v02). Never leave an exploratory file as the last one.
- **Before anything else, resolve the v02/v03 tie.** If v03's upload was actually the v02 file, the LB has not yet seen v03 at all.

## 6. Implications for the course grade

- **The 3-version story is flat on the LB** (0.8425 → 0.8477 → 0.8477). Use a baseline → D → final arc instead. On the holdout it reads 0.752 → 0.812 → 0.832/0.846, and on OOF 0.731 → 0.802 → 0.817.
  - Spend one submission **early** (not last) on the baseline LogReg, so the LB shows the gain too (expected about 0.75–0.78).
  - Tag every submission in git as the course requires.
- **Error analysis is the cheapest grade gain.** These are all ready-made from `arena/critic/*_out.txt`:
  - per-class MAP and the confusion list
  - MAP by duration bin
  - the duration-shift finding (§2b)
  - why label cleaning failed (74% top-1, so suspects are mostly hard but correct)
  - the test-mix ambiguity (0.805 / 0.828 / 0.867 for one prediction set)
  - LB-noise arithmetic showing why v02 and v03 cannot be told apart
- **Explainability risk.**
  - 8 agent pipelines are a lot to explain: 1,256-d features, Fisher vectors and LDA-kNN.
  - The final notebook needs only baseline, D and v03. Each member should own and commit one block: features, the noisy-weight study, kNN/LDA, error analysis.
  - Commits must come from members, not only from an automation account.
- **Compliance is fine:** LLMs only wrote code, there are no NNs, pretrained models or external data, and augmentation (if used) works on competition audio. Say so explicitly in the notebook.

## Sources
- FSDKaggle2018 task and dataset (19% public split; test distribution similar to train): https://arxiv.org/abs/1807.09902 , https://zenodo.org/record/2552860
- Alexandari, Kundaje, Shrikumar, EM with bias-corrected calibration for label shift: https://arxiv.org/abs/1901.06852
- Salamon & Bello, data augmentation for environmental sound (gains mostly for high-capacity models): https://arxiv.org/abs/1608.04363
- Lostanlen et al., PCEN: https://arxiv.org/pdf/1905.08352
- Classical feature + GBM pipelines on the same data: https://github.com/knstmrd/kagglefreesound , https://arxiv.org/pdf/1810.12832
