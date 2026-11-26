"""Member-level blend on the 620 checked clips (identical folds for every model).
Pool: the 5 final_top5 members (medhansh run.py artifacts), the v09 graph, and optional arena agents (arena/oof620/<X>_oof.npy).
Greedy forward selection with replacement (Caruana) on a linear blend, objective = class-balanced (uniform) MAP@3.
Honesty: nested, so selection runs on 4 folds and is scored on the 5th, compared with the final_top5 average.
Test: Sinkhorn balance 0.5 (as final_top5), then a small anchor toward the SUBMITTED final_top5 ranks
(+ANCHOR * [1, .45, .25]), which only breaks near-ties, because the rebuilt members match it on 95% of clips.
Usage: python src/fit_blend_members.py MED_DIR OUT.csv [ANCHOR] [AGENT ...]"""
import os, sys, joblib, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
med, out = sys.argv[1], sys.argv[2]; anchor = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05; agents = sys.argv[4:]
sys.path.insert(0, med); from p4.priors import sinkhorn_balance  # noqa
CL = [f"C{i:02d}" for i in range(1, 42)]
nz = lambda p: np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(1, keepdims=True)
MEM = ["multiview_noisy:ldaprop2.v4", "multiview_noisy:ldaprop2.v4a7", "multiview_sweep:ldaprop2.v4k35",
       "multiview_sweep:ldaprop2.fvsplit", "multiview_classrel:ldaprop2.v4"]
MEM += [m for m in os.environ.get("EXTRA_MEMBERS", "").split(",") if m]   # e.g. decoupled_T:ldaprop2.v6Tu (six-view runs)
arts = {t: joblib.load(os.path.join(med, "artifacts", t + ".joblib")) for t in {m.split(":")[0] for m in MEM}}
y = arts["multiview_noisy"]["y_checked"]; ids = arts["multiview_noisy"]["test_ids"]
O, T = {}, {}
for k in MEM:
    t, m = k.split(":"); n = "M_" + t + "_" + m.split(".")[1]; O[n], T[n] = nz(arts[t]["oof"][m]), nz(arts[t]["tst"][m]); SRC = globals().setdefault("SRC", {}); SRC[n] = k
GT = os.environ.get("GRAPH_TAG", "")   # "" = v09 graph; else arena/graph/{oof620,test}_<tag>.npy
if GT: O["G_graph"], T["G_graph"] = nz(np.load(os.path.join(ROOT, f"arena/graph/oof620_{GT}.npy"))), nz(np.load(os.path.join(ROOT, f"arena/graph/test_{GT}.npy")))
else: O["G_graph"], T["G_graph"] = nz(np.load(os.path.join(ROOT, "arena/graph/oof620_v09.npy"))), nz(np.load(os.path.join(ROOT, "submissions/sub_v10_graph3view_rebuild_proba.npy")))
for a in agents:
    O["A_" + a], T["A_" + a] = nz(np.load(os.path.join(ROOT, f"arena/oof620/{a}_oof.npy"))), nz(np.load(os.path.join(ROOT, f"arena/oof620/{a}_tst.npy")))
names = list(O); wc = 1 / np.bincount(y, minlength=41)[y]
def score(p, idx):
    r = (p[idx] > p[idx, y[idx]][:, None]).sum(1); ap = np.where(r < 3, 1 / (r + 1), 0); return (ap * wc[idx]).sum() / wc[idx].sum()
def greedy(idx, steps=25):
    cnt = {n: 0 for n in names}; acc = np.zeros_like(O[names[0]]); best = -1
    for s in range(steps):
        c = max(names, key=lambda n: score((acc + O[n]) / (s + 1), idx))
        new = score((acc + O[c]) / (s + 1), idx)
        if s >= 5 and new <= best: break          # at least 5 picks, then stop when no improvement
        acc += O[c]; cnt[c] += 1; best = max(best, new)
    tot = sum(cnt.values()); return {n: v / tot for n, v in cnt.items() if v}
mix = lambda w, D: sum(v * D[n] for n, v in w.items())
T5 = ["M_multiview_noisy_v4", "M_multiview_noisy_v4a7", "M_multiview_sweep_v4k35", "M_multiview_sweep_fvsplit", "M_multiview_classrel_v4"]
top5 = lambda D: sum(D[n] for n in T5) / 5   # the submitted final_top5 recipe (baseline)
allidx = np.arange(len(y))
for n in names: print(f"  {n:28s} OOF uniform {score(O[n], allidx):.4f}")
print(f"  {'final_top5 average':28s} OOF uniform {score(top5(O), allidx):.4f}")
nest, base = [], []
for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(y, y):
    w = greedy(tr); nest.append(score(mix(w, O), va)); base.append(score(top5(O), va))
d = np.array(nest) - np.array(base)
print(f"NESTED uniform: member blend {np.mean(nest):.4f} vs top5 {np.mean(base):.4f}  gain {d.mean():+.4f}  per fold {np.round(d, 4)}")
w = greedy(allidx); print("full-data weights:", {k: round(v, 3) for k, v in w.items()}, f"in-sample {score(mix(w, O), allidx):.4f}")
import json; json.dump({(SRC.get(k, k)): v for k, v in w.items()}, open(out.replace(".csv", "_weights.json"), "w"), indent=1)
np.save(out.replace(".csv", "_oof.npy"), mix(w, O)); np.save(out.replace(".csv", "_tst.npy"), nz(mix(w, T)))
P = sinkhorn_balance(nz(mix(w, T)), strength=0.5)
sub = pd.read_csv(os.path.join(med, "final", "final_top5_uniform_bal0.5.csv")).set_index("id").label.loc[ids]
R = np.zeros_like(P)
for i, lab in enumerate(sub):
    for r, c in enumerate(lab.split()): R[i, CL.index(c)] = [1, .45, .25][r]
top = np.argsort(-(P + anchor * R), 1)[:, :3]
pd.DataFrame({"id": ids, "label": [" ".join(CL[j] for j in r) for r in top]}).to_csv(out, index=False)
fin = R.argmax(1); print(f"wrote {out}: top-1 changed vs submitted final_top5 {np.mean(top[:, 0] != fin):.3f} (without anchor {np.mean(P.argmax(1) != fin):.3f})")
