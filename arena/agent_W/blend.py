import os, sys, itertools
import numpy as np
from exp import *
O = os.path.join(H, 'oofx')
names = sys.argv[1:]
P = {n: np.load(os.path.join(O, n + '.npy')) for n in names}
lab = df.label.values[ver_idx]
for n in names: print(n, [round(x, 4) for x in kit.scores(lab, P[n])])
grid = [0, 0.5, 1, 1.5, 2]
best = []
for w in itertools.product(grid, repeat=len(names)):
    if sum(w) == 0: continue
    Q = sum(wi * P[n] for wi, n in zip(w, names))
    s = kit.scores(lab, Q)
    best.append((s[0] + s[1], s, w))
best.sort(reverse=True)
for b in best[:8]: print(b[2], [round(x, 4) for x in b[1]])
