"""Compare a candidate OOF prediction (or log-blend of OOF files) against v03 on the shared verified folds.
Reports plain / trainmix (prior-corrected) / uniform MAP@3 and paired-bootstrap deltas.

  python arena/sandbox/gate.py NAME                  # candidate = arena/oof/NAME.npy
  python arena/sandbox/gate.py B:.33 A:.11 X:.56     # candidate = log-blend of OOF files
Gate for a new submission: d_plain >= +0.010, d_trainmix >= -0.003, d_uniform >= 0.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit  # noqa

lab = pd.read_csv(os.path.join(kit.OOF_DIR, "ids.csv")).label.values
W_TRAIN = kit.prior_weights(lab)
_c = pd.Series(lab).value_counts()
W_UNI = pd.Series(lab).map(1 / _c).values


def load(n):
    return np.load(os.path.join(kit.OOF_DIR, n + ".npy"))


def logblend(spec):
    P = np.exp(sum(w * np.log(np.clip(load(n) / load(n).sum(1, keepdims=True), 1e-6, 1)) for n, w in spec.items()))
    return P / P.sum(1, keepdims=True)


def per(P):
    return kit.map3_per(lab, P)


def metrics(p, idx=None):
    wt, wu = (W_TRAIN, W_UNI) if idx is None else (W_TRAIN[idx], W_UNI[idx])
    return np.array([p.mean(), (p * wt).sum() / wt.sum(), (p * wu).sum() / wu.sum()])


V03 = {"B": .33, "A": .11, "F": .56}


def compare(P, name="candidate", n_boot=2000, seed=0):
    pb, pc = per(logblend(V03)), per(P)
    mb, mc = metrics(pb), metrics(pc)
    rng = np.random.RandomState(seed); n = len(lab)
    bs = np.array([metrics(pc[i], i) - metrics(pb[i], i) for i in (rng.randint(0, n, n) for _ in range(n_boot))])
    d = mc - mb
    ok = d[0] >= 0.010 and d[1] >= -0.003 and d[2] >= 0
    print(f"v03        plain {mb[0]:.4f}  trainmix {mb[1]:.4f}  uniform {mb[2]:.4f}")
    print(f"{name[:10]:10s} plain {mc[0]:.4f}  trainmix {mc[1]:.4f}  uniform {mc[2]:.4f}")
    print("delta      " + "  ".join(f"{k} {d[i]:+.4f}±{bs[:, i].std():.4f} (P>0={np.mean(bs[:, i] > 0):.2f})"
                                    for i, k in enumerate(["plain", "trainmix", "uniform"])))
    print("GATE:", "PASS" if ok else "fail")
    return d, ok


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 1 and ":" not in a[0]:
        compare(load(a[0]), a[0])
    else:
        compare(logblend({x.split(":")[0]: float(x.split(":")[1]) for x in a}), "blend")
