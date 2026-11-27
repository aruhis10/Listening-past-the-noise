# Project 4: "Listening Past the Noise" (Group 21)

This is our entry for an ML course Kaggle competition (`project4`): **41-class audio classification** scored by **MAP@3**.
- **Training data:** 5,604 clips. Only 620 have verified labels (`checked = 1`), and about half of the rest are wrong.
- **Test data:** 1,592 clips.
- **Allowed methods:** classical ML only. No neural nets, pretrained embeddings or external data.

**Best public LB: 0.87728** (`sub-v16-2026-11-27`).

## Team
| Member | GitHub | Main contribution |
|---|---|---|
| Aruhi (representative) | `aruhis10` | EDA, evaluation arena (agents A–K), error analysis, graph label propagation v07–v09 |
| Medhansh | `medsdeds` | Multi-view LDA label-propagation pipeline (v10–v14), final training and inference notebooks |
| Prajeet | `prajeetk` (commits as `prajeetk17606-gif`) | Blend and fusion studies, seed bags (pk00–pk09); pk09a = final submission |

TA: Parth (`krinew`)

## Repository layout
| Folder | Contents |
|---|---|
| [`solution/`](solution/) | **The final model.** `final_3_versions.ipynb` is the course deliverable: 3 versions, data and error analysis, analysis of improvements. `01_train_final.ipynb` (training, saves artifacts), `02_inference_final.ipynb` (inference on test → `submission.csv`), `final_pipeline.py` (shared feature code), README with Kaggle steps and timing. |
| [`iterations/`](iterations/) | Index of every version v00–v16 (idea, author, code location, LB) and of the unsubmitted experiments, plus notes (`notes/EDA.md`, `notes/ARENA_RESULTS.md`). |
| `arena/` | Aruhi's experiment code: features, agents A–K, blends, graph propagation, diagnostics. Some of it is imported by `solution/`. |
| `medhansh/` | Medhansh's pipeline package (`p4/`), tools and results. Imported by `solution/`. |
| `src/` | Full-train submission scripts for v01–v09 and Prajeet's bag/fusion scripts. |
| `submissions/` | Every submitted CSV, plus `PK_NOTES.md`. |
| [`SUBMISSIONS.md`](SUBMISSIONS.md) | The submission log: tag, author, model, CV, public LB. |
| `docs/` | Contest description (`CONTEST.md`), course instructions PDF, and reference pipelines from other groups. |
| `eda/`, `referee/` | EDA script and figures; holdout labels and scores used for offline checks. |

## Setup
```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; use source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
kaggle competitions download project4 -p data   # unzip into data/ (git-ignored)
```
Then follow [`solution/README.md`](solution/README.md): run the training notebook, then the inference notebook.

## Submission versioning
Every Kaggle submission has a git tag `sub-vNN-YYYY-MM-DD` on the commit that produced it, and a row in `SUBMISSIONS.md`.
