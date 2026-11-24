"""Find non-negative blend weights over OOF predictions (arena/oof/<name>.npy, same verified folds).
Objective = mean of plain and prior-corrected MAP@3. Usage: python arena/blends/oof_blend.py D B W F S
"""
import os, sys, itertools
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sandbox"))
import kit  # noqa

OOF = kit.OOF_DIR
lab = pd.read_csv(os.path.join(OOF, "ids.csv")).label.values
w_prior = kit.prior_weights(lab)


def score(P):
    per = kit.map3_per(lab, P)
    return per.mean(), (per * w_prior).sum() / w_prior.sum()


def obj(P):
    a, b = score(P)
    return (a + b) / 2


def search(names, mode="prob", grid=np.arange(0, 1.01, 0.1), rounds=4):
    Ps = [np.load(os.path.join(OOF, n + ".npy")) for n in names]
    if mode == "log":
        Ps = [np.log(np.clip(p, 1e-6, 1)) for p in Ps]
    w = np.ones(len(Ps)) / len(Ps)
    comb = lambda w: sum(wi * p for wi, p in zip(w, Ps))
    best = obj(comb(w))
    for _ in range(rounds):
        for i in range(len(Ps)):
            for g in grid:
                w2 = w.copy(); w2[i] = g
                if w2.sum() == 0:
                    continue
                w2 = w2 / w2.sum(); s = obj(comb(w2))
                if s > best + 1e-5:
                    best, w = s, w2
    return w, score(comb(w))


if __name__ == "__main__":
    names = sys.argv[1:]
    for n in names:
        print(f"{n:>10}: plain={score(np.load(os.path.join(OOF, n + '.npy')))[0]:.4f}  prior={score(np.load(os.path.join(OOF, n + '.npy')))[1]:.4f}")
    for mode in ("prob", "log"):
        w, (a, b) = search(names, mode)
        print(f"[{mode}] weights={dict(zip(names, np.round(w, 2)))}  plain={a:.4f}  prior={b:.4f}")
