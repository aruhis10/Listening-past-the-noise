"""Per-class error analysis of a run/blend's out-of-fold predictions on the
checked clips: MAP@3 and top-1 accuracy per class, plus the most frequent
confusions. Writes results/<tag>_per_class.csv and results/<tag>_confusions.csv.

    python -I tools/per_class.py --tag blend_u10
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p4.ensemble import blend  # noqa: E402
from p4.metrics import top_k  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
a = ap.parse_args()

art = joblib.load(f"artifacts/{a.tag}.joblib")
yc, classes = art["y_checked"], art["classes"]
oof = blend(art["oof"], art["weights"]) if len(art["oof"]) > 1 else next(iter(art["oof"].values()))
top = top_k(oof, 3)
ap3 = ((top == yc[:, None]) / np.arange(1, 4)).sum(1)
df = pd.DataFrame({"label": classes[yc], "ap3": ap3, "top1": top[:, 0] == yc})
per = df.groupby("label").agg(n=("ap3", "size"), map3=("ap3", "mean"), acc=("top1", "mean"))
per = per.sort_values("map3")
os.makedirs("results", exist_ok=True)
per.round(4).to_csv(f"results/{a.tag}_per_class.csv")
wrong = top[:, 0] != yc
conf = (pd.DataFrame({"true": classes[yc[wrong]], "predicted": classes[top[wrong, 0]]})
        .value_counts().rename("count").reset_index())
conf.to_csv(f"results/{a.tag}_confusions.csv", index=False)
print("weakest classes:", ", ".join(f"{k} {v:.2f}" for k, v in per["map3"].head(8).items()))
print("strongest classes:", ", ".join(f"{k} {v:.2f}" for k, v in per["map3"].tail(5).items()))
print("top confusions (true->predicted):",
      ", ".join(f"{r.true}->{r.predicted} x{r.count}" for r in conf.head(8).itertuples()))
