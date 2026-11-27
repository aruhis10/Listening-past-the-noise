"""Which ensembling procedure generalises? 2-fold nested comparison of:
best single model, equal-weight average of the top-k models, and greedy.

    python -I tools/nested_select.py --tags noisy_mix prop_sweep ...
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from p4.ensemble import blend, greedy_ensemble  # noqa: E402
from p4.metrics import map_at_k  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--repeats", type=int, default=5)
a = ap.parse_args()

arts = [joblib.load(f"artifacts/{t}.joblib") for t in a.tags]
oof = {f"{t}:{m}": art["oof"][m] for t, art in zip(a.tags, arts) for m in art["oof"]}
yc = arts[0]["y_checked"]
cnt = np.bincount(yc, minlength=oof[next(iter(oof))].shape[1]).astype(float)
names = list(oof)


def score(p, idx):
    return map_at_k(yc[idx], p, w=1.0 / cnt[yc[idx]])


res = {k: [] for k in ("best1", "top3", "top5", "top8", "greedy")}
for seed in range(a.repeats):
    for fit, ev in StratifiedKFold(2, shuffle=True, random_state=seed).split(yc, yc):
        ranked = sorted(names, key=lambda n: -score(oof[n][fit], fit))
        res["best1"].append(score(oof[ranked[0]][ev], ev))
        for k in (3, 5, 8):
            res[f"top{k}"].append(score(np.mean([oof[n][ev] for n in ranked[:k]], 0), ev))
        evals = {"uniform": (1.0 / cnt[yc[fit]], None)}
        wts = greedy_ensemble({n: v[fit] for n, v in oof.items()}, yc[fit], evals, ("uniform",))
        res["greedy"].append(score(blend({n: v[ev] for n, v in oof.items()}, wts), ev))
for k, v in res.items():
    print(f"{k:7s} nested uniform MAP@3 = {np.mean(v):.4f} +/- {np.std(v) / np.sqrt(len(v)):.4f}")
ranked = sorted(names, key=lambda n: -score(oof[n], np.arange(len(yc))))
print("top models in-sample:", ", ".join(f"{n} {score(oof[n], np.arange(len(yc))):.4f}" for n in ranked[:8]))
