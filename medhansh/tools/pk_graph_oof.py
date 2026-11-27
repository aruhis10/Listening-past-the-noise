"""Out-of-fold (all 620 checked clips, run.py's folds) and test probabilities of the team's
v09 graph: arena/graph/lp.py from Prajeet's branch, views F+C+T, with the settings of
src/predict_v09_graph.py. Same procedure as the team's arena/graph/oof620.py, without its
muffled-clip printout, run against a checkout of the team repo without changing it.

Inputs in the checkout: arena/graph/_X_all.npz and _XT_all.npy (tools/pk_graph_inputs.py)
and _X2_all.npy (the team's arena/clean/extract.py --pad zero, then arena/graph/build_C.py).

    python -I tools/pk_graph_oof.py --wt <checkout> --out cache/v09
"""
import argparse
import os
import sys
import time
import types

import numpy as np
from sklearn.model_selection import StratifiedKFold

ap = argparse.ArgumentParser()
ap.add_argument("--wt", required=True)
ap.add_argument("--out", default="cache/v09")
ap.add_argument("--set", nargs="*", default=[], help="key=value overrides of the v09 settings")
ap.add_argument("--add-view", nargs="*", default=[],
                help="NAME=file.joblib (run.py --extra format): register an extra one-letter view, "
                     "e.g. K=cache/skm_w8_k1024.joblib, then use it with --set view=F+C+T+K")
a = ap.parse_args()

sys.modules["gate"] = types.ModuleType("gate")  # lp imports it only for its own CLI runs
sys.path.insert(0, os.path.join(a.wt, "arena", "sandbox"))
sys.path.insert(0, os.path.join(a.wt, "arena", "graph"))
import joblib  # noqa: E402
import lp  # noqa: E402

for item in a.add_view:  # extra views live in memory only; the checkout is not written to
    name, path = item.split("=", 1)
    ex = joblib.load(path)
    assert list(ex["train_ids"]) + list(ex["test_ids"]) == [str(i) for i in lp.IDS], f"{path}: node order"
    lp.VIEWS[name] = lp._std(np.vstack([ex["Xtr"], ex["Xte"]]))
    print(f"view {name}: {lp.VIEWS[name].shape} from {path}", flush=True)

cfg = dict(lp.DEF, tag="v09", lam=0.05, rel=1, k=10, alpha=0.8, gamma=0.3, mu=1.0,
           view="F+C+T", pview="F")
for kv in a.set:
    k, v = kv.split("=")
    cfg[k] = v if isinstance(lp.DEF[k], str) else type(lp.DEF[k])(v)
print(cfg, flush=True)

cpos = np.flatnonzero(lp.CHK)
yc = lp.YALL[cpos]
oof = np.zeros((len(cpos), 41))
t0 = time.time()
for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(cpos, yc)):
    seed = lp.CHK.copy()
    seed[cpos[va]] = False
    oof[va] = lp.propagate(lp.graph_for(cfg, seed), seed, cfg)[cpos[va]]
    print(f"fold {f} done ({time.time() - t0:.0f}s)", flush=True)
rank = (oof > oof[np.arange(len(yc)), yc][:, None]).sum(1)
ap3 = np.where(rank < 3, 1 / (rank + 1), 0)
w = 1 / np.bincount(yc, minlength=41)[yc]
print(f"OOF620 plain MAP@3 {ap3.mean():.4f}  uniform {np.sum(w * ap3) / w.sum():.4f}", flush=True)

T = lp.propagate(lp.graph_for(cfg, lp.CHK.copy()), lp.CHK.copy(), cfg)[lp.NTR:]
assert T.shape == (1592, 41) and np.isfinite(T).all()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
np.save(a.out + "_oof620.npy", oof)
np.save(a.out + "_test.npy", T)
print(f"saved {a.out}_oof620.npy {oof.shape} and {a.out}_test.npy {T.shape} "
      f"({time.time() - t0:.0f}s)")
