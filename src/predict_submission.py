"""Train a weighted blend of arena agents on the FULL train set (5,604 clips) and write a Kaggle submission.
Usage:
  python src/predict_submission.py OUT.csv agent_D:0.31 agent_B:0.47 agent_A:0.22 [--mode log|prob]
(default: agent_D + agent_B equal-weight prob blend = submission v01)
"""
import os, sys, time, argparse
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena", "blends"))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox"))
import kit  # noqa
from blend import Blend  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("members", nargs="*", default=["agent_D:1", "agent_B:1"])
ap.add_argument("--mode", default="prob", choices=["prob", "log"])
a = ap.parse_args()
names = [m.split(":")[0] for m in a.members]
weights = [float(m.split(":")[1]) if ":" in m else 1.0 for m in a.members]

train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test_ids = list(pd.read_csv(os.path.join(ROOT, "data", "test.csv")).id)

t = time.time()
model = Blend(names, weights, a.mode)
model.fit(train, os.path.join(ROOT, "data", "audio", "audio", "train"), os.path.join(ROOT, "work", "full_train", "features"))
print(f"fit done in {time.time()-t:.0f}s", flush=True)
P = model.predict_proba(test_ids, os.path.join(ROOT, "data", "audio", "audio", "test"), os.path.join(ROOT, "work", "test", "features"))
assert P.shape == (len(test_ids), 41) and np.isfinite(P).all()
np.save(a.out.replace(".csv", "_proba.npy"), P)

top = kit.top3(P)
sub = pd.DataFrame({"id": test_ids, "label": [" ".join(kit.CLASSES[j] for j in r) for r in top]})
ss = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"))
assert list(sub.columns) == list(ss.columns) and (sub.id.values == ss.id.values).all() and len(sub) == 1592
sub.to_csv(a.out, index=False)
print(f"wrote {a.out} ({len(sub)} rows, format OK) in {time.time()-t:.0f}s | {dict(zip(names, weights))} mode={a.mode}")
