"""Score our out-of-fold predictions on the team's 186-clip referee holdout, so
the numbers are directly comparable with the holdout column in ARENA_RESULTS.md.

    python -I tools/compare_holdout.py --data data --holdout ../referee/holdout_labels.csv \
        --tags classrel_lin blend4
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p4.ensemble import blend  # noqa: E402
from p4.metrics import map_at_k  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--holdout", required=True)
ap.add_argument("--tags", nargs="+", required=True)
a = ap.parse_args()

train = pd.read_csv(os.path.join(a.data, "train.csv"))
chk_ids = train.loc[train["checked"] == 1, "id"].astype(str).values
hold = pd.read_csv(a.holdout)
hid = next(c for c in hold.columns if c.lower() == "id")
pos = {k: i for i, k in enumerate(chk_ids)}
rows = np.array([pos[str(i)] for i in hold[hid] if str(i) in pos])
print(f"holdout clips found among checked rows: {len(rows)} / {len(hold)}")

for tag in a.tags:
    art = joblib.load(f"artifacts/{tag}.joblib")
    y = art["y_checked"][rows]
    for m, p in art["oof"].items():
        print(f"  {tag:18s} {m:16s} holdout MAP@3={map_at_k(y, p[rows]):.4f}")
    if len(art["oof"]) > 1 and art.get("weights"):
        ens = blend(art["oof"], art["weights"])
        print(f"  {tag:18s} {'ENSEMBLE':16s} holdout MAP@3={map_at_k(y, ens[rows]):.4f}")
