"""Score the pre-self-training predictions dumped during the kit run (S_DUMP_BASE=1)."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "sandbox"))
import kit
from sklearn.model_selection import StratifiedKFold
df = kit.load_train(); ver = df[df.checked == 1].reset_index(drop=True)
oof = np.zeros((len(ver), 41)); done = []
for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(ver, ver.label)):
    p = os.path.join(HERE, "base_preds", ver.id[te[0]] + ".npy")
    if os.path.exists(p):
        oof[te] = np.load(p); done += list(te)
        print(f"fold {f} base MAP@3 {kit.map3(ver.label[te], oof[te]):.4f}")
done = np.array(sorted(done)); print("base (no ST) OOF / prior-corrected:", kit.scores(ver.label.values[done], oof[done]))
