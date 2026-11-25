"""Evaluate cached components: alone and swapped for F in v03 (B .33, A .11, X .56)."""
import os, sys, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'sandbox'))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import gate
L = lambda n: np.load(os.path.join(HERE, '_oof', n + '.npy'))
def lg(P): return np.log(np.clip(P / P.sum(1, keepdims=True), 1e-6, 1))
def blend(P):
    Q = np.exp(.33 * lg(gate.load('B')) + .11 * lg(gate.load('A')) + .56 * lg(P)); return Q / Q.sum(1, keepdims=True)
base = gate.metrics(gate.per(gate.logblend(gate.V03)))
print('v03          ', ' '.join(f'{x:.4f}' for x in base))
pairs = sys.argv[1:] or sorted({os.path.basename(p)[3:-4] for p in glob.glob(os.path.join(HERE, '_oof', 'lr_*.npy'))})
for spec in pairs:
    lt, kt = (spec.split('+') + [spec])[:2] if '+' in spec else (spec, spec)
    if not os.path.exists(os.path.join(HERE, '_oof', f'kn_{kt}.npy')): kt = 'base'
    if not os.path.exists(os.path.join(HERE, '_oof', f'lr_{lt}.npy')): lt = 'base'
    lr, kn = L('lr_' + lt), L('kn_' + kt); P = .5 * lr + .5 * kn
    m = [gate.metrics(gate.per(x)) for x in (lr, kn, P, blend(P))]
    d = m[3] - base
    print(f'{lt:>10}+{kt:<10} LR {m[0][0]:.4f} kNN {m[1][0]:.4f} | P {m[2][0]:.4f}/{m[2][1]:.4f}/{m[2][2]:.4f} | blend d {d[0]:+.4f} {d[1]:+.4f} {d[2]:+.4f}')
