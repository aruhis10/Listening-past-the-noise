"""(1) Fully nested: beta chosen in an inner 4-fold CV (objective (plain+trainmix)/2) per outer fold.
(2) Correct paired bootstrap (gate.compare resamples rows but not the trainmix/uniform weights)."""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.model_selection import StratifiedKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nested_eval import O, y, gate, kit
from stacker import Stacker
MS = ["B", "A", "F"]; GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
WT, WU = gate.W_TRAIN, gate.W_UNI


def boot(pc, pb, n_boot=2000, seed=0):
    rng = np.random.RandomState(seed); n = len(pc); out = []
    for _ in range(n_boot):
        i = rng.randint(0, n, n)
        out.append([pc[i].mean() - pb[i].mean(),
                    ((pc[i] - pb[i]) * WT[i]).sum() / WT[i].sum(),
                    ((pc[i] - pb[i]) * WU[i]).sum() / WU[i].sum()])
    return np.array(out)


def report(P, name):
    pb, pc = gate.per(gate.logblend(gate.V03)), gate.per(P)
    d = gate.metrics(pc) - gate.metrics(pb); bs = boot(pc, pb)
    print(f"{name:12s} " + "  ".join(f"{k} {d[j]:+.4f}±{bs[:, j].std():.4f} (P>0={np.mean(bs[:, j] > 0):.2f})"
                                     for j, k in enumerate(["plain", "trainmix", "uniform"])), flush=True)


def fitpred(tr, te, b):
    st = Stacker(kind="wlog", models=MS, fixed_beta=b).fit({n: O[n][tr] for n in MS}, y[tr])
    return st.predict({n: O[n][te] for n in MS})


if __name__ == "__main__":
    report(np.load(os.path.join(kit.OOF_DIR, "K.npy")), "K(b=.2)")
    preds, chosen = [], []
    for r in range(3):
        P = np.zeros((len(y), 41))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(y, y):
            sc = []
            for b in GRID:
                Q = np.zeros((len(tr), 41))
                for itr, ite in StratifiedKFold(4, shuffle=True, random_state=7).split(y[tr], y[tr]):
                    Q[ite] = fitpred(tr[itr], tr[ite], b)
                p = kit.map3_per([kit.CLASSES[i] for i in y[tr]], Q)
                sc.append((p.mean() + (p * WT[tr]).sum() / WT[tr].sum()) / 2)
            b = GRID[int(np.argmax(sc))]; chosen.append(b)
            P[te] = fitpred(tr, te, b)
        preds.append(P)
        print("repeat", r, "plain/trainmix/uniform", gate.metrics(gate.per(P)).round(4), flush=True)
    print("chosen betas", chosen)
    Pn = np.mean(preds, 0); np.save(os.path.join(HERE, "nested_betaCV.npy"), Pn)
    report(Pn, "K(beta-CV)")
    # v03 + fixed shift, for reference
    pri = kit.load_train().label.value_counts(normalize=True).reindex(kit.CLASSES).values
    d = np.log((np.bincount(y, minlength=41) / len(y) + 1e-3) / pri); d -= d.mean()
    report(np.exp(np.log(gate.logblend(gate.V03)) + 0.1 * d), "v03+b.1(ins)")
