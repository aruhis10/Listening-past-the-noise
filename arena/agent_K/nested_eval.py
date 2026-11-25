"""Nested-CV evaluation of Agent K stackers on the 434 verified OOF rows.
Outer: RepeatedStratifiedKFold(5 folds x R seeds). Stacker fit on 4/5 of the OOF rows, predicts 1/5.
Per-repeat metrics are reported (mean +- sd over repeats); the repeat-averaged prediction is what gate sees.
Usage: python arena/agent_K/nested_eval.py [config names...]
"""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sandbox")); sys.path.insert(0, HERE)
import gate, kit  # noqa
from stacker import Stacker  # noqa

ids = pd.read_csv(os.path.join(kit.OOF_DIR, "ids.csv"))
lab = ids.label.values
y = np.array([kit.CIDX[l] for l in lab])
ALL = ["A", "B", "D", "F", "S", "W"]
O = {n: gate.load(n) for n in ALL}
cf = kit.load_clip_features(ids=ids.id)
META = np.c_[np.log(cf.duration.values), np.log(cf.peak.values + 1e-4)]

CONFIGS = {
    "wlog6": dict(kind="wlog", models=ALL, w_l2=1.0),
    "wlog6_l2_10": dict(kind="wlog", models=ALL, w_l2=10.0),
    "wlogBAF": dict(kind="wlog", models=["B", "A", "F"], w_l2=1.0),
    "wlog6_bias": dict(kind="wlog", models=ALL, w_l2=1.0, bias_l2=20.0),
    "wlog6_tmw": dict(kind="wlog", models=ALL, w_l2=1.0, tmw=True),
    "lgb6": dict(kind="lgbrank", models=ALL),
    "lgb6_meta": dict(kind="lgbrank", models=ALL, meta=True),
}


def nested(cfg, R=3):
    cfg = dict(cfg); use_meta = cfg.pop("meta", False); tmw = cfg.pop("tmw", False)
    preds = []
    for r in range(R):
        P = np.zeros((len(y), 41))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(y, y):
            sw = None
            if tmw:  # 50/50 mix of plain and trainmix weights, fit-fold only
                wt = gate.W_TRAIN[tr]; sw = 0.5 + 0.5 * wt / wt.mean()
            st = Stacker(**cfg).fit({n: O[n][tr] for n in O}, y[tr], META[tr] if use_meta else None, sample_weight=sw)
            P[te] = st.predict({n: O[n][te] for n in O}, META[te] if use_meta else None)
        preds.append(P)
    m = np.array([gate.metrics(gate.per(P)) for P in preds])
    return np.mean(preds, 0), m, st


if __name__ == "__main__":
    names = sys.argv[1:] or list(CONFIGS)
    for nm in names:
        P, m, st = nested(CONFIGS[nm])
        print(f"=== {nm}: per-repeat plain {m[:,0].mean():.4f}±{m[:,0].std():.4f} trainmix {m[:,1].mean():.4f} uniform {m[:,2].mean():.4f}")
        if hasattr(st, "a_"):
            print("   last-fold weights", dict(zip(st.models, np.round(st.a_, 3))))
        gate.compare(P, nm)
        np.save(os.path.join(HERE, f"nested_{nm}.npy"), P)
