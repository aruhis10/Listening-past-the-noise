# Kaggle submission log

CV = MAP@3 on the 434 verified sandbox clips, out-of-fold (plain / prior-corrected), or on the 186-clip holdout where stated.

| # | Git tag | Date | Author | Model / change | CV MAP@3 | Public LB |
|---|---|---|---|---|---|---|
| 1 | `sub-v01-2026-11-24` | 2026-11-24 | aruhis10 | Blend of agent D (LDA-kNN + LogReg) and agent B (BoAW + Fisher vector LogReg) | holdout 0.831 | 0.84247 |
| 2 | `sub-v02-2026-11-25` | 2026-11-25 | aruhis10 | Log-blend D .31 / B .47 / A .22 | 0.806 / 0.867 | 0.84774 |
| 3 | `sub-v03-2026-11-25` | 2026-11-25 | aruhis10 | Log-blend B .33 / A .11 / F .56 | 0.817 / 0.864, holdout 0.832 | **0.84774** |
| 4 | `sub-v04-2026-11-25` | 2026-11-25 | aruhis10 | Level-2 stacker over B/A/F + prior shift | 0.832 / 0.862 | 0.84317 |
| 5 | `sub-v05-2026-11-25` | 2026-11-25 | aruhis10 | v03 with F on silence-trimmed, repeat-padded audio | 0.830 / 0.872, holdout 0.8315 | 0.84423 |
| 6 | `sub-v06-2026-11-26` | 2026-11-26 | aruhis10 | Equal log-blend of B, A, D, F, F_trim, F_pcen (no tuned weights) | nested 0.830 / 0.868, holdout 0.853 | 0.8433 |
| 7 | `sub-v07-2026-11-26` | 2026-11-26 | aruhis10 | Transductive graph label propagation over train+test (LDA kNN graph, reliability-weighted noisy seeds, LogReg prior) | 0.822 / 0.860, holdout 0.844 | 0.84915 |
| 8 | `sub-v08-2026-11-26` | 2026-11-26 | aruhis10 | v07 graph with two feature views (F blocks + clean friend-style stats), one LDA kNN graph per view, averaged | 0.830 / 0.874, holdout 0.855 | 0.85689 |
| 9 | `sub-v09-2026-11-26` | 2026-11-26 | aruhis10 | Graph with three views (F blocks + clean stats + F blocks on trimmed audio) | 0.836 / 0.875, holdout 0.858 | (pending) |
| 10 | `sub-v10-2026-11-26` | 2026-11-26 | Medhansh | Average of 5 four-view LDA label-propagation models, balancing 0.5 | see medhansh/README.md | 0.87025 |
| 11 | `sub-v11-2026-11-26` | 2026-11-26 | Medhansh | Average of the 8 best multi-view variants | see medhansh/README.md | 0.86954 |
| 12 | `sub-v12-2026-11-26` | 2026-11-26 | Medhansh | Average of 13 multi-view variants | see medhansh/README.md | 0.86814 |
| 14 | `sub-v14-2026-11-27` | 2026-11-27 | Medhansh | Six-view decoupled LDA label propagation, 10-fold | see medhansh/README.md | 0.86603 |
| 16 | `sub-v16-2026-11-27` | 2026-11-27 | Prajeet (Medhansh's account) | **pk09a: 9-seed v4ust bag (0.6) + v09 graph (0.4), Sinkhorn balancing; final model in solution/** | OOF 0.889 (bag+graph) | **0.87728** |

The baseline (`submissions/sub_v00_baseline_logreg.csv`, CV 0.69–0.73) was never submitted.
