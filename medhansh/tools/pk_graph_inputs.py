"""Write the v09 graph's F and T views into a checkout of the team repo
(arena/graph/_X_all.npz and _XT_all.npy, both git-ignored there) from this folder's
agent-F caches. Those caches hold the same blocks (CLIP, D, MOD, MF40, TEMP, HP) as
arena/graph/build_X.py and build_views.py, in train.csv + test.csv order; T is the same
blocks on silence-trimmed audio. The C view comes from the team's own
arena/clean/extract.py + arena/graph/build_C.py.

    python -I tools/pk_graph_inputs.py --wt <team-repo checkout> --data data
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--wt", required=True)
ap.add_argument("--data", default="data")
ap.add_argument("--f", default="cache/teamF.joblib")
ap.add_argument("--t", default="cache/teamT.joblib")
a = ap.parse_args()

tr = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})["id"].tolist()
te = pd.read_csv(os.path.join(a.data, "test.csv"), dtype={"id": str})["id"].tolist()
out = os.path.join(a.wt, "arena", "graph")
for path, name in [(a.f, "F"), (a.t, "T")]:
    d = joblib.load(path)
    assert list(d["train_ids"]) == tr and list(d["test_ids"]) == te, f"{path}: id order differs"
    X = np.vstack([d["Xtr"], d["Xte"]]).astype(np.float32)
    assert np.isfinite(X).all(), f"{path}: non-finite values"
    if name == "F":
        np.savez(os.path.join(out, "_X_all.npz"), X=X, ids=np.array(tr + te, dtype=object),
                 n_train=len(tr))
    else:
        np.save(os.path.join(out, "_XT_all.npy"), X)
    print(f"{name} view {X.shape} blocks {d.get('blocks')}")
