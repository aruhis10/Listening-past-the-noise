"""Submission v07: transductive graph label propagation (Group 13 idea), single pipeline.
Nodes = all 5,604 train + 1,592 test clips (agent F's feature blocks, standardised). Embedding = LDA fit on training
labels (checked + unchecked), L2-normalised; cosine kNN graph k=10, T=0.1, symmetrised with mutual-edge boost.
Seeds = all 620 checked clips (weight 1) + unchecked clips at 0.05 x reliability (checked-only LogReg teacher rank
1/.5/.25/.05) + every node seeded with a LogReg prior (mu=1). Label spreading alpha=0.8, 30 iters, class-mass
calibration gamma=0.3. Offline (OOF) plain .822 / trainmix .860 / uniform .835; holdout .844.
Usage: python src/predict_v07_graph.py submissions/sub_v07_graph_lp.csv"""
import os, sys, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena", "graph")); sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox"))
import lp, kit  # noqa
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "submissions", "sub_v07_graph_lp.csv")
cfg = dict(lp.DEF, tag="v07", lam=0.05, rel=1, k=10, alpha=0.8, gamma=0.3, mu=1.0)
seed = lp.CHK.copy()                                   # all checked training clips
G = lp.knn_graph(lp.embed(cfg, seed), cfg["k"], cfg["T"], cfg["mb"])
F = lp.propagate(G, seed, cfg)[lp.NTR:]
test_ids = list(pd.read_csv(os.path.join(ROOT, "data", "test.csv")).id)
assert list(lp.IDS[lp.NTR:]) == test_ids and F.shape == (1592, 41) and np.isfinite(F).all()
np.save(out.replace(".csv", "_proba.npy"), F)
sub = pd.DataFrame({"id": test_ids, "label": [" ".join(kit.CLASSES[j] for j in r) for r in kit.top3(F)]})
ss = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"))
assert list(sub.columns) == list(ss.columns) and (sub.id.values == ss.id.values).all() and len(sub) == 1592
assert sub.label.str.split().str.len().eq(3).all() and sub.label.map(lambda s: len(set(s.split())) == 3).all()
sub.to_csv(out, index=False)
for v in ["sub_v03_blend_BAF", "sub_v06_blend6_equal"]:
    o = pd.read_csv(os.path.join(ROOT, "submissions", v + ".csv")); print(f"top-1 same as {v}: {(o.label.str[:3] == sub.label.str[:3]).mean():.3f}")
print(f"wrote {out} (1592 rows, format OK)")
