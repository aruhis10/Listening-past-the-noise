"""Fixed-weight blend -> submission CSV, same test post-processing as fit_blend_members.py
(Sinkhorn 0.5, then +0.05*[1,.45,.25] anchor to the submitted final_top5 ranks).
Usage: python src/make_fixed_sub.py MED_DIR OUT.csv 'art:model=w' ... ('graph=w' = v09 graph)"""
import os, sys, joblib, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
med, out, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, med); from p4.priors import sinkhorn_balance  # noqa
CL = [f"C{i:02d}" for i in range(1, 42)]
nz = lambda p: np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(1, keepdims=True)
ids = joblib.load(os.path.join(med, "artifacts", "multiview_noisy.joblib"))["test_ids"]
tst = 0
for s in specs:
    k, w = s.rsplit("=", 1)
    if k == "graph": t = np.load(os.path.join(ROOT, "submissions/sub_v10_graph3view_rebuild_proba.npy"))
    else: a, m = k.split(":"); t = joblib.load(os.path.join(med, "artifacts", a + ".joblib"))["tst"][m]
    tst = tst + float(w) * nz(t)
np.save(out.replace(".csv", "_tst.npy"), nz(tst))
P = sinkhorn_balance(nz(tst), strength=0.5)
sub = pd.read_csv(os.path.join(med, "final", "final_top5_uniform_bal0.5.csv")).set_index("id").label.loc[ids]
R = np.zeros_like(P)
for i, lab in enumerate(sub):
    for r, c in enumerate(lab.split()): R[i, CL.index(c)] = [1, .45, .25][r]
top = np.argsort(-(P + 0.05 * R), 1)[:, :3]
pd.DataFrame({"id": ids, "label": [" ".join(CL[j] for j in r) for r in top]}).to_csv(out, index=False)
pk07 = pd.read_csv(os.path.join(ROOT, "submissions/sub_pk07_pool14_blend.csv")).set_index("id").label.loc[ids].str.split().str[0].values
print(f"wrote {out}: top-1 changed vs final_top5 {np.mean(top[:, 0] != R.argmax(1)):.3f}, vs pk07 {np.mean(np.array(CL)[top[:, 0]] != pk07):.3f}")
