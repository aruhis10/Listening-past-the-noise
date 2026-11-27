# Iterations: every model we tried

This folder is the map of all our attempts, in order. Each one is a git tag (`git tag -n9` prints the details) and a row in [`../SUBMISSIONS.md`](../SUBMISSIONS.md). The final model is in [`../solution/`](../solution/).

**Where the code lives.** The experiment code stays in its original folders (`arena/`, `src/`, `medhansh/`). The final notebooks import from those folders by path, so moving them could break the submission pipeline. The table below gives the folder for each version.

## Timeline

| Version / tag | Author | Idea | Code | Public LB |
|---|---|---|---|---|
| v00 (not submitted) | Aruhi | Baseline: clip statistics + LogReg | `arena/baseline/`, `eda/` | — |
| `sub-v01-2026-11-24` | Aruhi | Blend of D (LDA-kNN + LogReg) and B (bag-of-audio-words + Fisher vectors) | `arena/agent_D`, `arena/agent_B`, `src/predict_submission.py` | 0.84247 |
| `sub-v02-2026-11-25` | Aruhi | Log-blend D / B / A | `arena/agent_A`, `src/predict_submission.py` | 0.84774 |
| `sub-v03-2026-11-25` | Aruhi | Log-blend B / A / F (F = D + modulation, temporal and HPSS blocks) | `arena/agent_F` | 0.84774 |
| `sub-v04-2026-11-25` | Aruhi | Level-2 stacker + prior shift | `arena/agent_K`, `src/predict_v04.py` | 0.84317 |
| `sub-v05-2026-11-25` | Aruhi | F on silence-trimmed, repeat-padded audio | `arena/prep/`, `src/predict_v05.py` | 0.84423 |
| `sub-v06-2026-11-26` | Aruhi | Equal 6-way blend, including a PCEN view | `arena/blends/`, `src/predict_v06.py` | 0.8433 |
| `sub-v07-2026-11-26` | Aruhi | **Transductive graph label propagation** over train + test | `arena/graph/lp.py`, `src/predict_v07_graph.py` | 0.84915 |
| `sub-v08-2026-11-26` | Aruhi | Graph with two feature views | `src/predict_v08_graph2view.py` | 0.85689 |
| `sub-v09-2026-11-26` | Aruhi | Graph with three views (adds trimmed audio) | `src/predict_v09_graph.py` | — |
| `sub-v10-2026-11-26` | Medhansh | Average of 5 four-view LDA label-propagation models, class balancing 0.5 | `medhansh/` | 0.87025 |
| `sub-v11-2026-11-26` | Medhansh | Average of the 8 best multi-view variants | `medhansh/` | 0.86954 |
| `sub-v12-2026-11-26` | Medhansh | Average of 13 multi-view variants | `medhansh/` | 0.86814 |
| `sub-v14-2026-11-27` | Medhansh | Six-view decoupled LDA label propagation, 10-fold | `medhansh/` | 0.86603 |
| **`sub-v16-2026-11-27`** | **Prajeet** (submitted from Medhansh's account) | **pk09a: 9-seed v4ust bag (0.6) + v09 graph (0.4), Sinkhorn balancing** | `src/run_full_bag.sh`, `submissions/PK_NOTES.md`, final notebooks in `solution/` | **0.87728** |

## Experiments that were not submitted (all documented)

| Experiment | Result | Where |
|---|---|---|
| EDA on the training set (noise rate, durations, class balance) | — | `notes/EDA.md`, `eda/` |
| Rounds 1–3: 10 competing agents, critique, GBM, duration ablation, self-training | Best single model: F | `notes/ARENA_RESULTS.md`, `arena/agent_*`, `arena/critic/` |
| Error analysis: per-class scores, confusions, muffled recordings, listening lists | Muffled clips score 0.75 vs 0.86 | `arena/diag/` |
| Hit-timing and PCEN features | No gain | `arena/event/`, `arena/prep/` |
| Correlation features + LightGBM/ExtraTrees + EM | 0.76 (below F's 0.81) | `arena/trees/REPORT.md` |
| Friend-pipeline ladder (V1 → noise-aware trees) | 0.597 → 0.780 | `arena/clean/`, `arena/clean/logs/` |
| Learned noise-matrix EM on F | No gain | `arena/emT/` |
| Medhansh rounds 3–7 (kernel LDA, CQT, graph cleaning, seed bags, patch views) | See notes | `medhansh/README.md`, `medhansh/results/` |
| Prajeet pk00–pk09 (rank fusion, pair specialists, 14-model pool, seed bags) | pk09a became sub-v16 | `submissions/PK_NOTES.md` |

## What moved the score
1. **Multi-view transductive label propagation.** One graph over training *and* test clips, seeded from checked labels, with noisy labels weighted by reliability. This took us from 0.848 (v03, blends of inductive models) to 0.857 (v08), then to 0.870 (Medhansh's four-view version).
2. **Averaging many seeds of the same pipeline** (pk09a, a 9-seed bag), then combining it with the v09 graph and class balancing gave 0.877.
3. **What did not transfer to the leaderboard:** blend-weight tuning and stacking on the 434 verified clips. v04, v05 and v06 each gained +0.013 offline and lost about 0.004 on the leaderboard, because they were selected on the same clips they were scored on.

The reference pipelines we learnt from (Group 13, and a classmate's noise pipeline) are in [`../docs/reference/`](../docs/reference/).
