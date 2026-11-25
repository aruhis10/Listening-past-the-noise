"""Fixed prior-shift strength beta (weights a_m learned in nested CV, no free bias)."""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nested_eval import nested, ALL, gate
base = gate.metrics(gate.per(gate.logblend(gate.V03)))
for ms in (ALL, ["B", "A", "F"]):
    for fb in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        P, m, st = nested(dict(kind="wlog", models=ms, fixed_beta=fb), R=5)
        print(f"{''.join(ms)} beta={fb}: per-repeat delta {(m.mean(0)-base).round(4)} avgpred delta {(gate.metrics(gate.per(P))-base).round(4)} a={st.a_.round(2)}", flush=True)
        np.save(os.path.join(HERE, f"nested_fb{fb}_{''.join(ms)}.npy"), P)
