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
