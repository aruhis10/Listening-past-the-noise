"""Referee setup: secret holdout split + agent sandbox. Train data only; test is never touched."""
import os, shutil
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_CSV = os.path.join(ROOT, "data", "train.csv")
SRC_AUDIO = os.path.join(ROOT, "data", "audio", "audio", "train")
SANDBOX = os.path.join(ROOT, "arena", "sandbox")
REF = os.path.join(ROOT, "referee")

rng = np.random.RandomState(2026)
df = pd.read_csv(SRC_CSV)
ver = df[df.checked == 1]
hold_ids = []
for lab, g in ver.groupby("label"):
    k = 12 if len(g) >= 40 else 3
    hold_ids += list(g.sample(k, random_state=rng).id)
hold = df[df.id.isin(hold_ids)].copy()
sand = df[~df.id.isin(hold_ids)].copy()
assert not set(hold.id) & set(sand.id)
assert hold.checked.eq(1).all() and set(hold.label) == set(df.label) == set(sand[sand.checked == 1].label)

os.makedirs(REF, exist_ok=True)
hold[["id", "label"]].to_csv(os.path.join(REF, "holdout_labels.csv"), index=False)
os.makedirs(os.path.join(REF, "holdout_pool", "audio"), exist_ok=True)
pd.DataFrame({"id": hold.id}).to_csv(os.path.join(REF, "holdout_pool", "ids.csv"), index=False)

os.makedirs(os.path.join(SANDBOX, "audio"), exist_ok=True)
sand.to_csv(os.path.join(SANDBOX, "train.csv"), index=False)


def place(ids, dst):
    for i in ids:
        s, d = os.path.join(SRC_AUDIO, i + ".wav"), os.path.join(dst, i + ".wav")
        if not os.path.exists(d):
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)


place(sand.id, os.path.join(SANDBOX, "audio"))
place(hold.id, os.path.join(REF, "holdout_pool", "audio"))
print(f"holdout={len(hold)}  sandbox={len(sand)} (verified {sand.checked.sum()})")
