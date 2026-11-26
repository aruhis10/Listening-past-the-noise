"""Submission pk02: fuse the team's final_top5 CSV (medhansh/final/final_top5_uniform_bal0.5.csv, copied to submissions/ext_final_top5.csv; public LB 0.87025) with the graph label-propagation
probabilities (v09 recipe, rebuilt: views F+C+T) and, optionally, other submitted CSVs as rank votes.
score(c) = a * R(rank of c in final_top5) + P_graph(c) + sum_k w_k * R(rank of c in CSV_k),  R = [1, .45, .25].
The graph term can only move a class above final_top5's pick when it is confident (margin > .55a at rank 2).
Usage: python src/predict_pk02_fuse.py OUT a GRAPH_PROBA.npy [csv:w ...]"""
import os, sys, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = [f"C{i:02d}" for i in range(1, 42)]; CI = {c: i for i, c in enumerate(CLASSES)}; R = [1.0, 0.45, 0.25]
out, a, P = sys.argv[1], float(sys.argv[2]), np.load(sys.argv[3])
ss = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv")); ids = ss.id.values
def rank_mat(path):
    d = pd.read_csv(path).set_index("id").label.loc[ids]; M = np.zeros((len(ids), 41))
    for n, lab in enumerate(d):
        for r, c in enumerate(lab.split()[:3]): M[n, CI[c]] = R[r]
    return M
assert P.shape == (len(ids), 41) and np.isfinite(P).all(); P = P / P.sum(1, keepdims=True)
FIN = rank_mat(os.path.join(ROOT, "submissions", "ext_final_top5.csv"))
S = a * FIN + P
for kv in sys.argv[4:]:
    f, w = kv.rsplit(":", 1); S += float(w) * rank_mat(f)
top = np.argsort(-(S + 1e-9 * FIN), 1)[:, :3]
sub = pd.DataFrame({"id": ids, "label": [" ".join(CLASSES[j] for j in r) for r in top]})
assert len(sub) == 1592 and sub.label.map(lambda s: len(set(s.split())) == 3).all()
sub.to_csv(out, index=False)
fin1 = FIN.argmax(1); print(f"{out}: top-1 changed vs final_top5 {np.mean(top[:, 0] != fin1):.3f}, "
                            f"vs graph {np.mean(top[:, 0] != P.argmax(1)):.3f}")
