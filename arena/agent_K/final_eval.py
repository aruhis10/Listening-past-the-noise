"""Gate the chosen stacker (BAF, beta=0.2 fixed prior shift, weights learned in nested CV) and save arena/oof/K.npy.
Also: v03 fixed weights + same prior shift (no learning), for attribution."""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.model_selection import StratifiedKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nested_eval import nested, ALL, gate, O, y, kit
from stacker import Stacker
P, m, st = nested(dict(kind="wlog", models=["B", "A", "F"], fixed_beta=0.2), R=5)
print("per-repeat metrics:\n", m.round(4))
gate.compare(P, "K_BAF_b.2")
np.save(os.path.join(kit.OOF_DIR, "K.npy"), P)
P6, _, _ = nested(dict(kind="wlog", models=ALL, fixed_beta=0.2), R=5)
gate.compare(P6, "K_ALL_b.2")
# v03 weights + prior shift with d from fold-train labels
pri = kit.load_train().label.value_counts(normalize=True).reindex(kit.CLASSES).values
Lv = np.log(gate.logblend(gate.V03))
for fb in (0.1, 0.2):
    Q = np.zeros_like(Lv)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=100).split(y, y):
        d = np.log((np.bincount(y[tr], minlength=41) / len(tr) + 1e-3) / pri); d -= d.mean()
        Q[te] = Lv[te] + fb * d
    gate.compare(np.exp(Q), f"v03+b{fb}")
st = Stacker(kind="wlog", models=["B", "A", "F"], fixed_beta=0.2).fit({n: O[n] for n in "BAF"}, y)
print("full-fit weights", dict(zip(st.models, st.a_.round(3))), "sum", st.a_.sum().round(3))
