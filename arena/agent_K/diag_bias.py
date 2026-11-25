"""Diagnostics: bias-strength sweep, and what the learned class bias correlates with."""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nested_eval import nested, O, y, lab, ALL, gate, kit
from stacker import Stacker
for bl in [5, 10, 20, 50, 100]:
    P, m, st = nested(dict(kind="wlog", models=ALL, w_l2=1.0, bias_l2=bl), R=3)
    d = gate.metrics(gate.per(P)) - gate.metrics(gate.per(gate.logblend(gate.V03)))
    print(f"bias_l2={bl}: per-repeat {m.mean(0).round(4)}  avgpred delta {d.round(4)}")
for ms in (["B", "A", "F"], ["B", "F", "S"], ["B", "D", "F", "S"]):
    P, m, st = nested(dict(kind="wlog", models=ms, w_l2=1.0, bias_l2=20), R=3)
    d = gate.metrics(gate.per(P)) - gate.metrics(gate.per(gate.logblend(gate.V03)))
    print(f"{ms} bias20: per-repeat {m.mean(0).round(4)}  delta {d.round(4)}")
st = Stacker(kind="wlog", models=ALL, w_l2=1.0, bias_l2=20).fit(O, y)
print("full-fit weights", dict(zip(ALL, st.a_.round(3))))
tr = kit.load_train()
pri = tr.label.value_counts(normalize=True).reindex(kit.CLASSES).values
ver = pd.Series(lab).value_counts(normalize=True).reindex(kit.CLASSES).fillna(0).values
v03 = gate.logblend(gate.V03)
meanp = v03.mean(0)
from scipy.stats import spearmanr
print("corr(b, log ver/train prior)", spearmanr(st.b_, np.log(ver / pri)))
print("corr(b, log ver freq / mean v03 pred)", spearmanr(st.b_, np.log(ver / meanp)))
print("b range", st.b_.min().round(2), st.b_.max().round(2))
