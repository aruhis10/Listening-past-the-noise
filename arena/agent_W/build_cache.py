import os, sys, time
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from wfeat import window_feats
SB = os.path.join(H, '..', 'sandbox')
FD = os.path.join(SB, 'features')
df = pd.read_csv(os.path.join(SB, 'train.csv'))
ids = list(df.id)
win = int(sys.argv[1])

def one(i):
    Fm = np.load(os.path.join(FD, 'frames', i + '.npy'))
    return window_feats(Fm, win=win, hop=win // 2)

t = time.time()
R = Parallel(n_jobs=2, batch_size=64)(delayed(one)(i) for i in ids)
X = np.vstack([r[0] for r in R]); L = np.concatenate([r[1] for r in R])
G = np.concatenate([np.full(len(r[0]), k) for k, r in enumerate(R)])
os.makedirs(os.path.join(H, 'cache'), exist_ok=True)
np.savez(os.path.join(H, 'cache', f'win{win}.npz'), X=X, L=L, G=G)
print(win, X.shape, time.time() - t)
