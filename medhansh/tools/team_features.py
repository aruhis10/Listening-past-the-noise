"""Build the team's agent-F feature blocks (CLIP + D + MOD + MF40 + TEMP + HP)
for every train and test clip, aligned with train.csv / test.csv order, so
run.py can use them via --extra (a second, independent representation).

Prerequisite (the team's extractor, run from the team repo):
    python -I arena/featurize.py <data>/audio/audio/train <feat-root>/train 14
    python -I arena/featurize.py <data>/audio/audio/test  <feat-root>/test  14

    python -I tools/team_features.py --repo <team-repo> --feat-root <feat-root> \
        --data data --out cache/teamF.joblib
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--feat-root", required=True)
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="cache/teamF.joblib")
ap.add_argument("--n-jobs", type=int, default=14)
a = ap.parse_args()

sys.path.insert(0, os.path.join(a.repo, "arena", "agent_F"))
import feats  # noqa: E402  (the team's agent-F feature code)

ORDER = ["CLIP", "D", "MOD", "MF40", "TEMP", "HP"]
audio_root = os.path.join(a.data, "audio", "audio")
tr_ids = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})["id"].tolist()
te_ids = pd.read_csv(os.path.join(a.data, "test.csv"), dtype={"id": str})["id"].tolist()
btr = feats.blocks(tr_ids, os.path.join(audio_root, "train"), os.path.join(a.feat_root, "train"),
                   n_jobs=a.n_jobs)
bte = feats.blocks(te_ids, os.path.join(audio_root, "test"), os.path.join(a.feat_root, "test"),
                   n_jobs=a.n_jobs, cols=btr["CLIP_cols"])
Xtr = np.hstack([btr[k] for k in ORDER]).astype(np.float32)
Xte = np.hstack([bte[k] for k in ORDER]).astype(np.float32)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
joblib.dump({"Xtr": Xtr, "Xte": Xte, "train_ids": tr_ids, "test_ids": te_ids,
             "blocks": {k: btr[k].shape[1] for k in ORDER}}, a.out)
print(f"saved {a.out}: train {Xtr.shape}, test {Xte.shape}, blocks "
      + ", ".join(f"{k}={btr[k].shape[1]}" for k in ORDER))
