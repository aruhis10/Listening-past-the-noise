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
