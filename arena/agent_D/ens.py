import sys, itertools, numpy as np, glob, os
from exp import y, splits, m3
yq = np.concatenate([y[q] for _, q in splits(3)])
P = {os.path.basename(f)[:-7]: np.load(f) for f in glob.glob('cache/*_k3.npy')}
for n, p in P.items(): print(n, round(m3(yq, p), 4))
names = [n for n in P if n.startswith('ff_')]
def lg(p): return np.log(np.clip(p, 1e-4, 1))
for r in [2, 3]:
    for c in itertools.combinations(names, r):
        a = m3(yq, sum(P[n] for n in c)); g = m3(yq, sum(lg(P[n]) for n in c))
        print(c, round(a, 4), round(g, 4))
