"""Prior-shift stacker: logit = sum_m a_m log p_m + beta*log(pi_ver/pi_train) (+ optional residual bias)."""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nested_eval import nested, ALL, gate
base = gate.metrics(gate.per(gate.logblend(gate.V03)))
cfgs = {"ps6": dict(kind="wlog", models=ALL, prior_shift=True),
        "psBAF": dict(kind="wlog", models=["B", "A", "F"], prior_shift=True),
        "ps6_b50": dict(kind="wlog", models=ALL, prior_shift=True, bias_l2=50),
        "ps6_b20": dict(kind="wlog", models=ALL, prior_shift=True, bias_l2=20)}
for nm, c in cfgs.items():
    P, m, st = nested(c, R=5)
    print(f"{nm:10s} per-repeat {m.mean(0).round(4)} (delta {(m.mean(0)-base).round(4)}) | beta(last) {st.beta_:.3f} a {dict(zip(st.models, st.a_.round(2)))}", flush=True)
    np.save(os.path.join(HERE, f"nested_{nm}.npy"), P)
    gate.compare(P, nm)
