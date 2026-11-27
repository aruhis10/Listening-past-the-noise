"""OOF probabilities of the v09 graph on ALL 620 checked clips, using medhansh/run.py's folds
(StratifiedKFold(5, shuffle=True, random_state=42) over checked rows in train.csv order), so the graph can be
blended with medhansh's pipeline on identical folds. Writes arena/graph/oof620_<tag>.npy (620 x 41, C01..C41)."""
import os, sys, numpy as np
from sklearn.model_selection import StratifiedKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import lp  # noqa
cfg = dict(lp.DEF, lam=0.05, rel=1, k=10, alpha=0.8, gamma=0.3, mu=1.0, view="F+C+T", pview="F", tag="v09")
for kv in sys.argv[1:]:
    k, v = kv.split("="); cfg[k] = v if isinstance(lp.DEF[k], str) else type(lp.DEF[k])(v)
cpos = np.flatnonzero(lp.CHK); yc = lp.YALL[cpos]; oof = np.zeros((len(cpos), 41))
for f, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(cpos, yc)):
    seed = lp.CHK.copy(); seed[cpos[va]] = False
    oof[va] = lp.propagate(lp.graph_for(cfg, seed), seed, cfg)[cpos[va]]
    print(f"fold {f} done", flush=True)
rank = (oof > oof[np.arange(len(yc)), yc][:, None]).sum(1); ap = np.where(rank < 3, 1 / (rank + 1), 0)
w = 1 / np.bincount(yc, minlength=41)[yc]
print(f"[{cfg['tag']}] OOF620 plain MAP@3 {ap.mean():.4f}  uniform {np.sum(w * ap) / w.sum():.4f}")
import pandas as pd  # muffled = recording bandwidth < 8 kHz (arena/diag definition), from work/clean stats
bw = pd.read_pickle(os.path.join(HERE, "..", "..", "work/clean/train_zero_stats.pkl")).X_BW_eff_bw.loc[lp.IDS[cpos]].values
for nm, m in [("muffled", bw < 8000), ("full-band", bw >= 8000)]:
    print(f"   {nm:9s} n={m.sum():3d} plain MAP@3 {ap[m].mean():.4f}")
np.save(os.path.join(HERE, f"oof620_{cfg['tag']}.npy"), oof)
T = lp.propagate(lp.graph_for(cfg, lp.CHK.copy()), lp.CHK.copy(), cfg)[lp.NTR:]   # full-data fit -> test
np.save(os.path.join(HERE, f"test_{cfg['tag']}.npy"), T); print("saved test proba", T.shape)
