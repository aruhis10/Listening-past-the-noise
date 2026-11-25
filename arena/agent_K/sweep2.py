"""Bias strength x fit-weighting sweep (R=5 repeats), plus LightGBM ranking stacker."""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nested_eval import nested, ALL, gate, CONFIGS
base = gate.metrics(gate.per(gate.logblend(gate.V03)))
def show(nm, P, m):
    print(f"{nm:28s} per-repeat {m.mean(0).round(4)} sd_plain {m[:,0].std():.4f} | avgpred delta {(gate.metrics(gate.per(P)) - base).round(4)}", flush=True)
for bl in [3, 5, 10, 20]:
    for tmw in (False, True):
        P, m, _ = nested(dict(kind="wlog", models=ALL, w_l2=1.0, bias_l2=bl, tmw=tmw), R=5)
        show(f"wlog6 bias{bl} tmw={tmw}", P, m)
        np.save(os.path.join(HERE, f"nested_wlog6_b{bl}_tmw{int(tmw)}.npy"), P)
for nm in ["lgb6", "lgb6_meta"]:
    P, m, _ = nested(CONFIGS[nm], R=2)
    show(nm, P, m); np.save(os.path.join(HERE, f"nested_{nm}.npy"), P)
