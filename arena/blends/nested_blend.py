"""Honest blend search: blend weights are tuned on 4/5 of the 434 verified OOF clips and scored on the other 1/5
(repeated over 3 seeds). Compares fixed recipes and tuned log-blends against v03."""
import sys, itertools, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "arena/sandbox"); import kit
ids = pd.read_csv("arena/oof/ids.csv"); y = ids.label.map(kit.CIDX).values; n = len(y)
POOL = ["B", "A", "D", "F", "F_trim", "F_pcen"]
LG = {m: np.log(np.clip((lambda p: p / p.sum(1, keepdims=True))(np.load(f"arena/oof/{m}.npy")), 1e-6, 1)) for m in POOL}
def ap(S): t = np.argsort(-S, 1)[:, :3]; return sum((t[:, k] == y) / (k + 1) for k in range(3))
def blend(w): return sum(w[m] * LG[m] for m in w if w[m])
FIXED = {"v03": {"B": .33, "A": .11, "F": .56}, "v05": {"B": .33, "A": .11, "F_trim": .56},
         "F-avg3 (F,Ftrim,Fpcen equal)": {"B": .33, "A": .11, "F": .19, "F_trim": .19, "F_pcen": .18},
         "F-avg3 no A": {"B": .33, "F": .22, "F_trim": .23, "F_pcen": .22},
         "all6 equal": {m: 1 / 6 for m in POOL}}
GRID = [w for w in itertools.product(np.arange(0, 1.01, .1), repeat=len(POOL)) if abs(sum(w) - 1) < 1e-6]
GA = np.array(GRID); print(len(GRID), "grid points")
S_all = np.stack([LG[m] for m in POOL])                     # (M,n,41)
def best_w(idx):
    best, bw = -1, None
    for w in GA:
        s = ap(np.tensordot(w, S_all[:, idx], 1)) if False else None
    return bw
# fast: evaluate every grid point once on all clips -> per-clip AP matrix (G,n)
AP = np.empty((len(GA), n), np.float32)
for g, w in enumerate(GA):
    AP[g] = ap(np.tensordot(w, S_all, 1))
res = {k: [] for k in list(FIXED) + ["tuned grid"]}; chosen = []
for seed in range(3):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + seed).split(np.zeros(n), y):
        g = AP[:, tr].mean(1).argmax(); chosen.append(GA[g])
        res["tuned grid"].append((te, AP[g, te]))
        for k, w in FIXED.items(): res[k].append((te, ap(blend(w))[te]))
print("\n=== nested OOF MAP@3 (mean over 3 seeds x 5 outer folds) ===")
base = np.mean([a.mean() for _, a in res["v03"]])
for k, v in res.items():
    m = np.mean([a.mean() for _, a in v]); print(f"{k:32s} {m:.4f}  (vs v03 {m-base:+.4f})")
c = np.array(chosen); print("\ntuned weights chosen per fold (mean / std):")
print(pd.DataFrame({"mean": c.mean(0), "std": c.std(0)}, index=POOL).round(2).T.to_string())
top = np.argsort(-AP.mean(1))[:5]
print("\nbest grid points on ALL clips (optimistic):"); [print(dict(zip(POOL, GA[g].round(1))), round(AP[g].mean(), 4)) for g in top]
