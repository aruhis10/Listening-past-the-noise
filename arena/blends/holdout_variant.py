"""Fit a sandbox solution on the full sandbox and predict the 186 holdout clips from a chosen holdout feature dir
(for preprocessing variants the referee cannot route). Usage: holdout_variant.py SOL.py NAME HOLDOUT_FEAT_SUBDIR"""
import os, sys, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox")); import kit
sol, name, sub = sys.argv[1:4]
POOL = os.path.join(ROOT, "referee", "holdout_pool"); ids = list(pd.read_csv(os.path.join(POOL, "ids.csv")).id)
m = kit.load_solution(sol); m.fit(kit.load_train(), kit.AUDIO_DIR, kit.FEAT_DIR)
P = np.asarray(m.predict_proba(ids, os.path.join(POOL, "audio"), os.path.join(POOL, sub)), float)
np.save(os.path.join(ROOT, "referee", "preds", name + ".npy"), P)
lab = pd.read_csv(os.path.join(ROOT, "referee", "holdout_labels.csv")).set_index("id").loc[ids].label.values
print(name, "holdout MAP@3 %.4f" % kit.map3(lab, P))
