"""Train the D+B blend on the FULL train set (5,604 clips) and write a Kaggle submission for the test set.
Usage: python src/predict_submission.py submissions/sub_v01_blend_DB.csv
"""
import os, sys, time
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena", "blends"))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox"))
import kit  # noqa
from blend import Blend  # noqa

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "submissions", "sub_v01_blend_DB.csv")
train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test_ids = list(pd.read_csv(os.path.join(ROOT, "data", "test.csv")).id)

t = time.time()
model = Blend(["agent_D", "agent_B"])
model.fit(train, os.path.join(ROOT, "data", "audio", "audio", "train"), os.path.join(ROOT, "work", "full_train", "features"))
print(f"fit done in {time.time()-t:.0f}s", flush=True)
P = model.predict_proba(test_ids, os.path.join(ROOT, "data", "audio", "audio", "test"), os.path.join(ROOT, "work", "test", "features"))
assert P.shape == (len(test_ids), 41) and np.isfinite(P).all()
np.save(out.replace(".csv", "_proba.npy"), P)

top = kit.top3(P)
sub = pd.DataFrame({"id": test_ids, "label": [" ".join(kit.CLASSES[j] for j in r) for r in top]})
sub.to_csv(out, index=False)
print(f"wrote {out} ({len(sub)} rows) in {time.time()-t:.0f}s")
