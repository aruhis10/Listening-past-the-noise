# prajeet/blend-fusion candidates (2026-11-26)

`ext_final_top5.csv` is a copy of `medhansh/final/final_top5_uniform_bal0.5.csv` (public LB 0.87025).
`sub_pk00_graph3view_rebuild.csv` is v09 (`src/predict_v09_graph.py`) rebuilt from scratch. The C view
(`arena/graph/build_C.py`) is rebuilt from `arena/clean/extract.py --pad zero`, non-`X_` columns, because
the original `_X2_all.npy` builder was not committed. Its probabilities are saved as `sub_pk00_graph3view_rebuild_proba.npy`
(git-ignored, so regenerate it). Holdout 0.853 (original v09: 0.858). OOF plain 0.829 / trainmix 0.865 / uniform 0.845.

| File | How | Top-1 changed vs final_top5 |
|---|---|---|
| `sub_pk01a_rankfuse_fin_lean.csv` | `src/rankfuse.py`: top5 1.0, v09 .4, v08 .25, v03 .15 (rank votes) | 3.9% |
| `sub_pk01b_rankfuse_balanced.csv` | `src/rankfuse.py`: top5 1.0, v09 .5, v08 .3, v03 .2 | 9.6% |
| `sub_pk02a_fuse_top5_graph_a0.4.csv` | `src/predict_pk02_fuse.py OUT 0.4 sub_pk00_graph3view_rebuild_proba.npy` | 4.2% |
| `sub_pk02b_fuse_top5_graph_a0.25.csv` | same, a=0.25 | 7.2% |

None of the fusions can be validated offline, because final_top5 has no OOF probabilities on the same folds.

## pk03: validated blend (final_top5 rebuilt + v09 graph on identical folds)

final_top5 was rebuilt with medhansh's `run.py` (the 3 runs in `medhansh/README.md`; equal average of the 5 members).
The rebuilt test top-1 matches the submitted CSV on 95.0% of clips. The graph OOF on all 620 checked clips uses
`arena/graph/oof620.py` with run.py's folds (StratifiedKFold(5, shuffle, 42)).
`src/fit_blend_top5_graph.py` searches the blend weight and runs the honesty checks:

| | OOF uniform MAP@3 (620 checked) |
|---|---|
| final_top5 (rebuilt) | 0.8678 |
| v09 graph | 0.8560 |
| linear blend w=0.45 (in-sample best) | 0.8758 (+0.008; bootstrap 95% CI −0.0005..+0.0169) |
| **nested** (weight picked on 4 folds, scored on the 5th) | 0.8693 vs 0.8678, **+0.0015**; per fold −0.020..+0.015 |

`sub_pk03_top5graph_lin0.45_bal0.5.csv` uses Sinkhorn balance at 0.5, as final_top5 does. Top-1 changed vs the submitted final_top5: 6.2%.
The honest expected gain is small (about +0.002 to +0.008) and within public-LB noise.

## pk04: member-level greedy blend (`src/fit_blend_members.py`)

The pool is the 5 final_top5 members plus the v09 graph, all on identical folds. Caruana greedy selection (linear, objective uniform MAP@3).
Selection is nested: it runs on 4 folds and is scored on the 5th.

| | uniform MAP@3 |
|---|---|
| final_top5 average | 0.8678 |
| **nested member blend** | **0.8718 (+0.0041)**; per fold −0.0025, +0.0071, +0.0056, +0.0107, −0.0005 |
| full-data weights | noisy_v4 .167, sweep_fvsplit .333, classrel_v4 .167, graph .333 (in-sample 0.8772) |

Test: Sinkhorn 0.5, then an anchor of +0.05 × [1, .45, .25] toward the submitted final_top5 ranks (this breaks only near-ties).
Top-1 changed vs submitted final_top5: 4.6%.

## pk05 (tested, not kept): add arena agents B and F to the member pool

Agent OOF on the same 620-clip folds (`arena/oof620_agent.py`): B uniform 0.8220, F 0.8187.
Nested gain over final_top5: +F only +0.0020, +B+F +0.0017. Both are worse than pk04's +0.0041, so pk04 remains the best.
The stat- and encoding-based LogReg models are too weak (about 0.82) to add useful diversity to the propagation models (about 0.866).

## Muffled-clip "weak spot": investigated, turned out to be a class-mix effect (no model change kept)

Muffled = recording bandwidth < 8 kHz (26% of train, 30% of test). Raw OOF MAP@3 on the 620 checked clips:
final_top5 muffled 0.836 vs full-band 0.872; v09 graph 0.814 vs 0.864.

Fixes tried (`arena/prep/featurize_lp.py`: 4 kHz low-pass, 128 mel bands over 0-4 kHz; view `L` and `aug` option in `arena/graph/lp.py`):

| Graph (620-clip OOF) | plain | uniform | muffled | full-band |
|---|---|---|---|---|
| v09 F+C+T (baseline) | 0.8513 | 0.8560 | 0.8135 | 0.8635 |
| F+C+T+L (band-limited 4th view) | 0.8556 | 0.8555 | 0.8190 | 0.8674 |
| F+C+L (L replaces T) | 0.8489 | 0.8529 | 0.8190 | 0.8586 |
| F+C+T + low-passed LDA/prior copies (aug=1) | 0.8503 | 0.8489 | 0.8102 | 0.8632 |
| L only | 0.8266 | 0.8317 | 0.7903 | 0.8383 |
| L+C | 0.8452 | 0.8506 | 0.8079 | 0.8571 |

In the member blend, F+C+T+L gives a nested gain of +0.0016 vs +0.0041 with v09, so it is not kept.

**Why nothing works:** muffled clips score 0.8355, while the class-mix expectation (each clip scored at its class mean) is 0.8302.
Within the same class, muffled clips score higher than full-band ones (weighted gap −0.09 over 26 classes).
Being muffled is largely a property of the class (C32 10/10, C26 10/10, C12 9/10, C07 9/10 checked clips muffled), so bandwidth is
a useful cue, and band-limiting throws it away. The real weak spot is a handful of hard classes (e.g. C26 0.65, C04 0.63).

## pk06: pk04 + pair specialists (`src/pair_specialists.py`) — current best

For the most-confused class pairs, a binary LogReg on F + C features (checked clips plus unchecked clips of the two classes at weight 0.1, C=0.01, balanced)
re-splits the pair's probability on clips whose top 2 is exactly that pair: p_a' = (p_a+p_b)·((1−λ)·p_a/(p_a+p_b) + λ·q_a).
Fully nested: in each outer fold, the pairs, the number of pairs P and λ come from inner 4-fold CV on the training folds only.

| | uniform MAP@3 (620 checked, outer folds) |
|---|---|
| pk04 base | 0.8772 |
| pk04 + specialists | 0.8788, **+0.0015**; per fold 0, 0, 0, +0.0061, +0.0015 (never worse) |

Full-data choice: P=15, λ=0.5. Pairs: C05/C11, C08/C38, C19/C26, C14/C38, C05/C26, C03/C27, C17/C37, C20/C38, C08/C16, C02/C39,
C10/C36, C13/C39, C23/C38, C15/C35, C28/C39. Test top-1 changed vs pk04: 1.1%.
Note: the pk04 base here uses its full-data blend weights (in-sample, 0.8772). The honest pk04 gain over final_top5 is still the
nested +0.0041, so pk06 is about +0.005–0.006 over final_top5.

## pk07: pool of 14 (final_top5 members + Medhansh's six-view-era models + v09 graph) — current best

`src/run_sixview_members.sh` reruns Medhansh's round-2 runs (from his commit cbdb0f2 / experiments.csv) on run.py's folds:
decoupled_T (v6Tu, v6Tust), decoupled_v4 (v4u, v4ust), views_T (v5T, v6Tst), selftrain_v4 (st50, st25).
teamT = agent F's features on silence-trimmed audio (`tools/team_features.py --feat-root <trim caches>`).
Six-view split (1108, 3668, 4258, 4874, 5464); u = lda_weights=uniform + --strategy classrel --w-checked 1; st = self_train=1.

| Model (620-clip OOF, uniform MAP@3) | score |
|---|---|
| v4ust | 0.8797 |
| v6Tst / v6Tu / st50 / v6Tust | 0.8749 / 0.8736 / 0.8712 / 0.8709 |
| v5T / v4u / st25 | 0.8671 / 0.8650 / 0.8587 |
| equal average of these 8 (stand-in for final_top8) | 0.8773 |
| final_top5 average | 0.8678 |

Greedy blend over the 14-model pool (`EXTRA_MEMBERS=... src/fit_blend_members.py`):
**nested 0.8795, +0.0117 over final_top5, every fold positive** (+0.002, +0.016, +0.029, +0.004, +0.008).
That is about +0.002 over the top8 stand-in. Full-data weights: v4ust 0.4, v09 graph 0.4, v4a7 0.2 (in-sample 0.8878).
`sub_pk07_pool14_blend.csv` uses Sinkhorn 0.5 and the 0.05 anchor to final_top5. Top-1 changed vs final_top5: 6.0%.
Pair specialists on top of pk07: nested +0.0000 (inner CV turned them off in 4 of 5 folds), so they are not used.

## pk08: seed bag of v4ust, plus pseudo-labels from pk07 (tested)
`src/run_bag_pseudo.sh` (adds `--fold-seed` to run.py so the outer folds stay at 42 while the model/FV seed changes).
| Model (620-clip OOF, uniform MAP@3) | score |
|---|---|
| v4ust, seeds 42 / 1 / 2 / 3 / 4 | 0.8797 / 0.8838 / 0.8748 / 0.8749 / 0.8790 |
| **seed bag of 5 (no weights fitted)** | **0.8871** |
| bag .6 + v09 graph .4 (picked from 3 fixed mixes) | 0.8891 |
| pk07 (nested, honest) / pk07 weights in-sample | 0.8795 / 0.8878 |
| v4ust + pk07 pseudo-labels (p>=0.7, 781 test rows) | 0.8720 |
| v6Tst + pk07 pseudo-labels | 0.8840 (vs 0.8749; may be slightly optimistic, since pk07 saw every fold) |
Greedy over the bigger pool doesn't help: nested 0.8796 (with bag) and 0.8778 (with pseudo runs), because selection overfits.
Submissions: `sub_pk08_v4ust_seedbag.csv` (bag alone) and `sub_pk08g_seedbag_graph.csv` (bag .6 + graph .4), both with Sinkhorn 0.5 and the 0.05 anchor.

## pk09: 9-seed v4ust bag + full-data refits (`src/run_full_bag.sh`)
Seeds 5–8 OOF: 0.8788 / 0.8772 / 0.8900 / 0.8785. Bag of 9: 0.8860 alone, 0.8874 with .6 bag + .4 graph (bag of 5: 0.8891; the gap is noise).
`--full-only` refits on all 620 checked clips (test only; can't be scored offline): 97–98% top-1 agreement with the fold average per seed, 98.8% for the bag.
`sub_pk09a_bag9_graph.csv` (fold average) changes 1.3% of top-1 vs pk08g; `sub_pk09b_bag9full_graph.csv` (full refits) changes 1.6%.
Public-LB history: six-view models (final_top8, final_top13, v13 10-fold) score higher offline but lower publicly; four-view v4ust plus the graph holds up.
