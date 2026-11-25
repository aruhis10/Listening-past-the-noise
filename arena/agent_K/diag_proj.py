"""Is the class-bias gain a prior shift? Remove the bias component along d=log(pi_ver/pi_train) at predict time."""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nested_eval import O, y, ALL, gate, kit
from stacker import Stacker
pri = kit.load_train().label.value_counts(normalize=True).reindex(kit.CLASSES).values
base = gate.metrics(gate.per(gate.logblend(gate.V03)))
for bl in [10, 20]:
    res = {k: [] for k in ["full", "noprior", "prioronly", "nobias"]}
    for r in range(5):
        Ps = {k: np.zeros((len(y), 41)) for k in res}
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(y, y):
            st = Stacker(kind="wlog", models=ALL, w_l2=1.0, bias_l2=bl).fit({n: O[n][tr] for n in O}, y[tr])
            ver = np.bincount(y[tr], minlength=41) / len(tr)
            d = np.log((ver + 1e-3) / pri); d -= d.mean()
            b = st.b_ - st.b_.mean(); proj = (b @ d) / (d @ d) * d
            for k, bb in [("full", st.b_), ("noprior", b - proj), ("prioronly", proj), ("nobias", 0 * b)]:
                st2 = Stacker(kind="wlog", models=ALL); st2.a_, st2.b_ = st.a_, bb
                Ps[k][te] = st2.predict({n: O[n][te] for n in O})
        for k in res: res[k].append(gate.metrics(gate.per(Ps[k])))
    for k in res: print(f"bias{bl} {k:10s} per-repeat delta vs v03 {(np.mean(res[k],0)-base).round(4)}")
