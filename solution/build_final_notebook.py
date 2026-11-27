"""Builds and executes solution/final_3_versions.ipynb (no jupyter needed: cells are exec'd in one namespace,
stdout and matplotlib figures are stored as notebook outputs). Run from the repo root:
    .venv/Scripts/python.exe solution/build_final_notebook.py"""
import base64, io, json, os, sys, contextlib, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "solution", "final_3_versions.ipynb")

C = []
def md(s): C.append(("markdown", s.strip("\n")))
def code(s): C.append(("code", s.strip("\n")))

md(r"""
# Listening Past the Noise: final notebook (Group 21)

**Task.** Classify 41 sound categories with MAP@3 as the metric.
- **Training data:** 5,604 clips. Only **620 have verified labels** (`checked = 1`), and about half of the rest are wrong.
- **Test data:** 1,592 clips.
- **Allowed methods:** classical ML only.

The notebook has three parts:
1. **Code for the three selected model versions.** Each version produces its submission CSV.
2. **Data and error analysis.**
3. **Analysis of the improvements**, with markdown records of the intermediate results.

| Version | Git tag | Idea | Public LB |
|---|---|---|---|
| **V1** | `sub-v01-2026-11-24` | Inductive models: LDA-cosine-kNN + LogReg (agent D) blended with bag-of-audio-words / Fisher vectors (agent B), noisy rows down-weighted | **0.84247** |
| **V2** | `sub-v08-2026-11-26` | **Transductive graph label propagation** over train *and* test clips, two feature views, reliability-weighted noisy seeds | **0.85689** |
| **V3** | `sub-v16-2026-11-27` | Multi-view LDA label-propagation **seed bag** (9 feature seeds × 5 folds) + three-view graph + Sinkhorn class balancing | **0.87728** |

There are three run switches. Set `RUN_Vx = True` to retrain that version from raw features and rewrite its CSV.
- **Off:** the cell loads the submitted CSV and checks it.
- **Approximate run times on 8 CPUs:**
  - V1: about 15 min
  - V2: about 3 min, using cached features
  - V3: about 40 min (training 24 min plus inference 9 min on 18 CPUs; see `solution/README.md`)

Where to find more:
- every other attempt: [`../iterations/README.md`](../iterations/README.md)
- the full submission log: [`../SUBMISSIONS.md`](../SUBMISSIONS.md)
""")

code(r"""
import os, sys, subprocess, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "solution" else os.getcwd()
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox")); import kit
PY = sys.executable
RUN_V1, RUN_V2, RUN_V3 = False, True, False          # V2 is cheap, so it runs live in this saved copy
SUB = lambda f: os.path.join(ROOT, "submissions", f)
def check_csv(path):
    s = pd.read_csv(path); ss = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"))
    ok = (list(s.columns) == list(ss.columns) and len(s) == 1592 and (s.id.values == ss.id.values).all()
          and s.label.map(lambda x: len(set(x.split())) == 3).all())
    print(f"{os.path.basename(path)}: {len(s)} rows, format {'OK' if ok else 'BAD'}"); return s
print("repo:", ROOT)
""")

md(r"""
## 1. Data analysis
""")
code(r"""
tr = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
cnt = tr.groupby(["label", "checked"]).size().unstack(fill_value=0).rename(columns={0: "unverified", 1: "verified"})
print(f"train clips {len(tr)}, verified {tr.checked.sum()} ({tr.checked.mean():.1%}); classes {tr.label.nunique()}")
print(f"verified per class: min {cnt.verified.min()}, median {int(cnt.verified.median())}, max {cnt.verified.max()}")
print(f"unverified per class: min {cnt.unverified.min()}, max {cnt.unverified.max()}  (imbalance x{cnt.unverified.max()/cnt.unverified.min():.0f})")
ax = cnt.sort_values("unverified").plot.barh(stacked=True, figsize=(7, 8), color=["#c9c9c9", "#2b6cb0"])
ax.set_xlabel("clips"); ax.set_title("Training clips per class (blue = verified label)"); plt.tight_layout()
""")
code(r"""
props = pd.read_csv(os.path.join(ROOT, "arena", "diag", "clip_props.csv")).merge(tr, on="id")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for c, lab in [(1, "verified"), (0, "unverified")]:
    ax[0].hist(np.log10(props[props.checked == c].dur), bins=40, alpha=.6, density=True, label=lab)
    ax[1].hist(props[props.checked == c].bw_hz / 1000, bins=40, alpha=.6, density=True, label=lab)
ax[0].set_xlabel("log10 duration (s)"); ax[1].set_xlabel("effective bandwidth (kHz)"); ax[0].legend(); plt.tight_layout()
print(props.groupby("checked")[["dur", "active_frac", "bw_hz"]].median().round(2).rename(index={0: "unverified", 1: "verified"}))
print(f"band-limited (<8 kHz, muffled) clips: {(props.bw_hz < 8000).mean():.1%}")
""")
md(r"""
**What the data analysis shows:**
- **Very few clean labels.** There are 620 verified clips, 10–40 per class, against 4,984 unverified ones, and the unverified count per class ranges from 2 to 232.
- **The noisy labels are about half wrong.** A LogReg teacher trained on verified clips only agrees with just **30%** of the unverified labels (`arena/clean/logs/R3_rel.log`). The EDA estimates the noise rate at about 50%.
- **Strong class imbalance among unverified clips.** The class mix of the noisy rows differs from the clean one, so a model's assumed class proportions matter.
- **Noisy clips are longer** (median 5.2 s vs 3.6 s), and **27% of clips are band-limited ("muffled")**.

**Consequences for the models:**
- Validate on verified clips only.
- Give the noisy rows a low weight.
- Correct the class mix.
""")

md(r"""
## 2. Version 1: inductive models (public LB 0.84247)
- **Features:** frame log-mel + MFCC statistics (590 per clip), plus band statistics (`arena/featurize.py`).
- **Agent D:** standardised features, then LDA (on all rows), then cosine kNN (k = 100, T = 0.1), averaged with LogReg (C = 0.05). Unverified rows get weight 0.05.
- **Agent B:** a soft bag-of-audio-words histogram (K = 256) and Fisher vectors (GMM-64) on PCA-40 frames, then LogReg.
- **Submission:** an equal-weight probability blend of D and B, trained on all 5,604 clips (`src/predict_submission.py`).
""")
code(r"""
v1 = SUB("sub_v01_blend_DB.csv")
if RUN_V1:
    subprocess.run([PY, os.path.join(ROOT, "src", "predict_submission.py"), v1, "agent_D:1", "agent_B:1", "--mode", "prob"], check=True, cwd=ROOT)
s1 = check_csv(v1)
""")

md(r"""
## 3. Version 2: transductive graph label propagation (public LB 0.85689)
The idea came from studying Group 13's pipeline (`docs/reference/`). All train **and test** clips become nodes of a neighbour graph, and labels spread from the trusted clips to their neighbours.

1. **Two feature views.** View F is the team feature blocks (1,206 features). View C is the "clean" statistics (1,205 features, n_fft 1024, MFCC + Δ + ΔΔ, chroma, contrast, modulation). Each view is embedded with LDA fitted on training labels, then L2-normalised.
2. **One graph per view.** Each is a cosine kNN graph (k = 10, weights exp((s − 1)/0.1)) with reciprocal edges boosted; the two graphs are averaged.
3. **Seeds:**
   - verified clips at weight 1
   - unverified clips at 0.05 × **reliability**, where a teacher trained on verified clips only ranks the given label: 1st → 1, 2nd → 0.5, 3rd → 0.25, otherwise 0.05
   - every node also gets a LogReg prior (μ = 1)
4. **Label spreading** F ← 0.8·S·F + 0.2·Y (30 iterations), then class-mass calibration (γ = 0.3).

Code: `arena/graph/lp.py`, `src/predict_v08_graph2view.py`.
""")
code(r"""
v2 = SUB("sub_v08_graph2view.csv"); v2_new = os.path.join(ROOT, "work", "final", "v2_rerun.csv")
if RUN_V2:
    os.makedirs(os.path.dirname(v2_new), exist_ok=True)
    r = subprocess.run([PY, os.path.join(ROOT, "src", "predict_v08_graph2view.py"), v2_new], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-400:]); new = check_csv(v2_new); old = pd.read_csv(v2)
    print(f"rerun vs submitted v08: top-1 agreement {(new.label.str[:3] == old.label.str[:3]).mean():.3f}")
s2 = check_csv(v2)
""")

md(r"""
## 4. Version 3: final model, seed bag + graph (public LB 0.87728)
This is Prajeet's pk09a, built on Medhansh's multi-view pipeline (`medhansh/p4/`) and Aruhi's graph.

- **v4ust seed bag (weight 0.6).** Four-view LDA label propagation over four views:
  - our clip features + bag-of-frames
  - Fisher vectors
  - team clip statistics
  - team frame blocks

  Seed weights come from class precision, and the model uses self-training. It is averaged over **9 feature seeds × 5 fold models**.
- **The three-view v09 graph (weight 0.4)**, from the V2 family: F, C and F on silence-trimmed audio.
- **Post-processing.** Sinkhorn class balancing (0.5), then a 0.05 rank anchor, then the top 3.

The training and inference code (`01_train_final.ipynb`, `02_inference_final.ipynb`, `final_pipeline.py`) follows the Kaggle rules:
- artifacts are saved with `joblib`
- feature extraction is identical in training and inference
- the inference run is timed

With `RUN_V3`, this cell executes those two notebooks' code in order.
""")
code(r"""
v3 = SUB("sub_pk09a_bag9_graph.csv")
if RUN_V3:
    for nbf in ["01_train_final.ipynb", "02_inference_final.ipynb"]:
        nb = json.load(open(os.path.join(ROOT, "solution", nbf), encoding="utf-8")); cwd = os.getcwd(); os.chdir(os.path.join(ROOT, "solution"))
        g = {"__name__": "__main__"}
        try:
            for c in nb["cells"]:
                if c["cell_type"] == "code": exec("".join(c["source"]), g)
        finally: os.chdir(cwd)
    v3 = os.path.join(ROOT, "work", "final", "submission.csv")
s3 = check_csv(v3)
""")

md(r"""
## 5. Intermediate results (all submissions)
CV is MAP@3 on verified clips only, out-of-fold (plain / train-class-mix weighted). "Holdout" is a 186-clip verified set kept aside for honest checks.

| # | Idea | CV (plain / trainmix) | Holdout | Public LB |
|---|---|---|---|---|
| v00 | Baseline LogReg on clip statistics (not submitted) | 0.69–0.73 | — | — |
| **v01 (V1)** | D + B blend | 0.806 / 0.852 | 0.831 | **0.84247** |
| v02 | D + B + A log-blend | 0.805 / 0.867 | 0.830 | 0.84774 |
| v03 | B + A + F log-blend (F adds modulation, temporal and HPSS blocks) | 0.817 / 0.864 | 0.832 | 0.84774 |
| v04 | stacker + prior shift | 0.832 / 0.862 | — | 0.84317 |
| v05 | F on silence-trimmed audio | 0.830 / 0.872 | 0.832 | 0.84423 |
| v06 | equal 6-way blend | 0.830 / 0.868 | 0.853 | 0.8433 |
| v07 | graph propagation, one view | 0.822 / 0.860 | 0.844 | 0.84915 |
| **v08 (V2)** | graph, two views | 0.830 / 0.874 | 0.855 | **0.85689** |
| v09 | graph, three views | 0.836 / 0.875 | 0.858 | — |
| v10 | average of 5 four-view LP models + balancing (Medhansh) | — | — | 0.87025 |
| v11 / v12 | averages of 8 / 13 variants | — | — | 0.86954 / 0.86814 |
| v14 | six-view decoupled LP, 10-fold | — | — | 0.86603 |
| **v16 (V3)** | 9-seed v4ust bag + v09 graph + Sinkhorn balancing (Prajeet) | OOF 0.889 | — | **0.87728** |

Other experiments, all with no gain:
- friend-pipeline trees: 0.597 → 0.780 CV
- EM noise models
- PCEN and hit features
- Fisher-vector graph view
- tuned blends
""")
code(r"""
lb = pd.DataFrame({"v": ["v01","v02","v03","v04","v05","v06","v07","v08","v10","v11","v12","v14","v16"],
                   "lb": [.84247,.84774,.84774,.84317,.84423,.8433,.84915,.85689,.87025,.86954,.86814,.86603,.87728]})
fig, ax = plt.subplots(figsize=(9, 3.2)); col = ["#e53e3e" if v in ("v01","v08","v16") else "#a0aec0" for v in lb.v]
ax.bar(lb.v, lb.lb, color=col); ax.set_ylim(.835, .882); ax.set_ylabel("public LB MAP@3")
ax.set_title("Public leaderboard by submission (red = the three selected versions)")
for i, r in lb.iterrows(): ax.text(i, r.lb + .0007, f"{r.lb:.3f}", ha="center", fontsize=7)
plt.tight_layout()
print(f"gain V1 -> V2: {.85689-.84247:+.4f};  V2 -> V3: {.87728-.85689:+.4f};  total {.87728-.84247:+.4f}")
""")

md(r"""
## 6. Error analysis
These use out-of-fold predictions on the 434 verified sandbox clips. Every prediction comes from a model that never saw that clip's label.
- **V1:** D + B.
- **V2:** the two-view graph, scored on the same folds.
""")
code(r"""
ids = pd.read_csv(os.path.join(ROOT, "arena", "oof", "ids.csv")); y = ids.label.map(kit.CIDX).values
def ap(P): t = np.argsort(-P, 1)[:, :3]; return sum((t[:, k] == y) / (k + 1) for k in range(3))
L = lambda n: np.load(os.path.join(ROOT, "arena", "oof", n + ".npy"))
P1 = (L("D") / L("D").sum(1, keepdims=True) + L("B") / L("B").sum(1, keepdims=True)) / 2; P2 = L("LP_vFpC")
E = ids.assign(v1=ap(P1), v2=ap(P2), pred2=np.array(kit.CLASSES)[P2.argmax(1)])
print(f"OOF MAP@3  V1 {E.v1.mean():.4f}   V2 {E.v2.mean():.4f}")
pc = E.groupby("label")[["v1", "v2"]].mean(); pc["gain"] = pc.v2 - pc.v1
print("\nworst classes for V2 (MAP@3):"); print(pc.sort_values("v2").head(8).round(3).to_string())
print("\nclasses V2 improved most:"); print(pc.sort_values("gain", ascending=False).head(6).round(3).to_string())
fig, ax = plt.subplots(figsize=(10, 3)); o = pc.sort_values("v2").index
ax.bar(range(41), pc.loc[o, "v1"], width=.4, label="V1", color="#a0aec0"); ax.bar(np.arange(41) + .4, pc.loc[o, "v2"], width=.4, label="V2", color="#2b6cb0")
ax.set_xticks(np.arange(41) + .2); ax.set_xticklabels(o, rotation=90, fontsize=7); ax.set_ylabel("MAP@3"); ax.legend(); ax.set_title("Per-class MAP@3 (verified OOF)"); plt.tight_layout()
""")
code(r"""
pr = props.set_index("id").loc[ids.id]
groups = {"band-limited (<8 kHz)": pr.bw_hz.values < 8000, "full-band": pr.bw_hz.values >= 8000, "short (<1.7 s)": pr.dur.values < 1.7,
          "long (>7 s)": pr.dur.values > 7, "sparse (active<50%)": pr.active_frac.values < .5, "dense (active>90%)": pr.active_frac.values > .9}
print(pd.DataFrame({g: [m.sum(), E.v1[m].mean(), E.v2[m].mean()] for g, m in groups.items()}, index=["n", "V1", "V2"]).T.round(3).to_string())
cf = E[E.pred2 != E.label].groupby(["label", "pred2"]).size().sort_values(ascending=False).head(8)
print("\nmost frequent V2 confusions (true -> predicted):"); print(cf.to_string())
v3pc = pd.read_csv(os.path.join(ROOT, "medhansh", "results", "final_top5_per_class.csv"))
print("\nV3 family (Medhansh's final_top5, OOF on all 620 verified clips): worst classes"); print(v3pc.sort_values("map3").head(6).to_string(index=False))
""")
code(r"""
u = pd.read_csv(os.path.join(ROOT, "eda", "unverified_oof.csv"))
dis = u[u.given != u.pred]
print(f"unverified clips where the model disagrees with the given (noisy) label: {len(dis)} of {len(u)} ({len(dis)/len(u):.1%})")
print("confident disagreements (model is sure, label says otherwise):")
print(dis.sort_values("p_max", ascending=False).head(8).round(3).to_string(index=False))
""")
md(r"""
**What the error analysis shows:**
- **Weak classes.** The same few classes are hard for every version (C35, C39, C08, C03, C34, C26). With only 10 verified examples each (7 in our offline folds), their scores are also the least certain.
- **The confusions are acoustically plausible.** Listening to them while debugging (not for labelling) showed, for example, that C03 (rapid bursts) and C27 (sparse explosions over time) differ mainly in their timing structure.
- **Muffled, band-limited recordings** score about 0.1 below full-band clips. They were the largest systematic weakness we measured.
- **The noisy labels are often confidently wrong.** This is why the reliability weighting, and propagation seeded mainly from verified clips, work better than training on the given labels.
""")

md(r"""
## 7. Analysis of the improvements

**V1 → V2 (+0.0144 LB).** We moved from inductive models to **transductive label propagation**:
- **Test clips join the graph,** so groups of similar test clips reinforce each other's labels. An inductive classifier can't do that.
- **Seeds come mainly from verified clips.** Noisy labels enter only at a small weight, scaled by how reliable a verified-only teacher finds them.
- **Each extra feature view gave a separate, LB-confirmed step.** One view scored 0.849, and the second view (n_fft 1024 statistics) raised it to 0.857.

**V2 → V3 (+0.0204 LB):**
- **More views** inside each propagation model (bag-of-frames, Fisher vectors, team frame blocks).
- **Variance reduction.** The model is averaged over 9 feature seeds × 5 folds of the same pipeline.
- **The v09 graph as a second component.**
- **Sinkhorn class balancing,** which corrects the class-mix difference between the noisy training labels and the test set.

**What did not help, and why that matters:**
- **Tuned blends, stacking and prior shifts** (v04–v06) each gained +0.013 offline and *lost* about 0.004 on the LB. They were selected on the same 434 verified clips they were scored on, a selection bias.
- **Tree ensembles on rich statistics** (LightGBM/XGBoost/RF, even with noise-aware weights) reached at most 0.78 CV. That is below the linear-LDA + neighbour methods at about 0.83.
- **Hard label cleaning, self-training on test, and EM noise models** were neutral or harmful.

**Lessons:**
- With few clean labels, **representations plus neighbourhood structure** (LDA, graphs, propagation) beat more flexible classifiers.
- **Only gains confirmed on a separate holdout (and then the LB)** were trustworthy.
""")

md(r"""
## 8. Capabilities and limitations of the best model (V3)

**Capabilities:**
- It scores **0.877 public MAP@3** using only classical methods: LDA projections, kNN graphs, label propagation, LogReg, GMM/k-means encoders.
- **It is robust to label noise.** Propagation is seeded mainly by verified clips, and noisy labels enter only at reliability-scaled weights.
- **It uses the structure of the test set.** The model is transductive: similar test clips reinforce each other.
- **Its parts are interpretable.** Every component is a linear projection or a neighbourhood vote, so a wrong prediction can be traced back to the training clips near it.

**Limitations:**
- **It is weak on a few classes.** C34, C26, C39, C04 and C35 stay at about 0.2–0.6 MAP@3, and their verified examples (10 each, except C39) are too few to fit a reliable projection.
- **Muffled, band-limited recordings** score about 0.1 below full-band ones.
- **Being transductive means the graph is refitted at inference.** That is fast (about 1.5 min), but test-time predictions depend on which other test clips are present.
- **Offline validation is noisy and prone to selection bias.** It has only 434–620 verified clips, so small CV gains (< 0.01) did not reliably carry over to the leaderboard.
- **Inference is costly:** about 9 min on 18 CPUs, because of the 9-seed bag and the feature extraction. That is longer on Kaggle's 4 cores.
""")

md(r"""
## 9. Individual contributions
Each member's work is recorded in their own git commits on `main`. `git log --author=<name>` lists them.

| Member | GitHub | Contributions |
|---|---|---|
| Aruhi (group representative) | `aruhis10` | Repository and Kaggle setup, contest summary and EDA. The fair offline evaluation setup (sandbox, secret holdout, out-of-fold protocol, gates). Agents A–K across three rounds, with critique, GBM, duration and preprocessing studies. Submissions **v01–v09**, including **V1 (v01)**. Error analysis (muffled recordings, confusions, listening lists). The friend-pipeline tree ladder and EM noise models. **Transductive graph label propagation (v07–v09), i.e. V2 (v08)** and the graph component of V3. Repository restructure and this notebook. |
| Medhansh | `medsdeds` | The multi-view LDA label-propagation pipeline (`medhansh/p4`): decoupled LDA/seed weights, trimmed-audio views, self-training, class balancing, many ablation rounds (kernel LDA, CQT, graph cleaning, seed bags, patch views). Submissions **v10–v14** (0.866–0.870). The final training and inference notebooks (`solution/01_*`, `02_*`, `final_pipeline.py`), and the Kaggle setup of the final run. |
| Prajeet | `prajeetk` (commits appear as `prajeetk17606-gif`) | Blend and fusion studies (pk00–pk09): rank and probability fusion, pair specialists, a 14-model pool, a muffled-clip investigation, and **seed bags with full-data refits**. **pk09a = V3 / sub-v16 (0.87728)**. |
""")


def run_cells(cells):
    cwd = os.getcwd(); os.chdir(os.path.join(ROOT, "solution")); g = {"__name__": "__main__"}; out_cells = []; n = 0
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(True)}
        if kind == "code":
            n += 1; buf = io.StringIO(); outs = []
            try:
                with contextlib.redirect_stdout(buf): exec(src, g)
            except Exception:
                buf.write(traceback.format_exc())
            if buf.getvalue(): outs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(True)})
            for fn in plt.get_fignums():
                b = io.BytesIO(); plt.figure(fn).savefig(b, format="png", dpi=90, bbox_inches="tight")
                outs.append({"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": ["<Figure>"]}})
            plt.close("all"); cell.update(execution_count=n, outputs=outs)
            print(f"cell {n} done", "(ERROR)" if "Traceback" in buf.getvalue() else "", flush=True)
        out_cells.append(cell)
    os.chdir(cwd); return out_cells


nb = {"cells": run_cells(C), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", OUT)
