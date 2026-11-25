"""Post-hoc combos of saved harness outputs: python combo.py NAME [NAME2 ...]
Prints LR/kNN mixes and the v03-swap (B .33, A .11, X .56) metrics vs the same swap with T_base-style base."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); AR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(AR, 'sandbox'))
import gate

L = lambda P: np.log(np.clip(P / P.sum(1, keepdims=True), 1e-6, 1))


def swap(P):
    Q = np.exp(.33 * L(gate.load('B')) + .11 * L(gate.load('A')) + .56 * L(P))
    return Q / Q.sum(1, keepdims=True)


def m(P):
    return gate.metrics(gate.per(P))


for name in sys.argv[1:]:
    o = dict(np.load(os.path.join(HERE, f'_oof_{name}.npz')))
    base = m(o['base']); sb = m(swap(o['base']))
    print(f'== {name}  base {base.round(4)}  swap(base) {sb.round(4)}')
    rs = [k[2:] for k in o if k.startswith('lr') and k != 'lr0']
    for r in rs:
        for kn in ['knn0', 'knn' + r]:
            for a in [0.3, 0.5, 0.7]:
                P = a * o['lr' + r] + (1 - a) * o[kn]
                d, ds = m(P) - base, m(swap(P)) - sb
                print(f'  lr{r}*{a}+{kn}: d {d.round(4)}  swap d {ds.round(4)}')
