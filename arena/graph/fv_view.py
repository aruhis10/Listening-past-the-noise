"""Fisher-vector graph view (Group 13's representation). Frames = [MFCC30 | dMFCC30] from the clean extraction
(work/clean/{train,test}_repeat_frames.npz). Unsupervised: diagonal GMM-32 fit on frames of UNCHECKED training clips
only (<=35 frames per clip, <=65k frames), Fisher vector (1st+2nd order, 2*32*60 dims), signed sqrt + L2, then PCA-256.
Writes arena/graph/_XV_all.npy aligned to the graph node order (train.csv + test.csv)."""
import os, numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
tr = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); te = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
Ftr = np.load(os.path.join(ROOT, "work", "clean", "train_repeat_frames.npz"))
Fte = np.load(os.path.join(ROOT, "work", "clean", "test_repeat_frames.npz"))
frames = [Ftr[i].astype(np.float32) for i in tr.id] + [Fte[i].astype(np.float32) for i in te.id]
rng = np.random.RandomState(0)
pool = [f[rng.choice(len(f), min(35, len(f)), replace=False)] for f, c in zip(frames[:len(tr)], tr.checked) if c == 0]
pool = np.vstack(pool); pool = pool[rng.choice(len(pool), min(65000, len(pool)), replace=False)]
mu, sd = pool.mean(0), pool.std(0) + 1e-6
gmm = GaussianMixture(32, covariance_type="diag", max_iter=100, reg_covar=1e-3, random_state=0).fit((pool - mu) / sd)
w, m, s = gmm.weights_, gmm.means_, np.sqrt(gmm.covariances_)


def fisher(f):
    x = (f - mu) / sd; g = gmm.predict_proba(x); T = len(x)
    d = (x[:, None, :] - m[None]) / s[None]                          # (T, K, D)
    u = (g[:, :, None] * d).sum(0) / (T * np.sqrt(w)[:, None])
    v = (g[:, :, None] * (d ** 2 - 1)).sum(0) / (T * np.sqrt(2 * w)[:, None])
    fv = np.concatenate([u.ravel(), v.ravel()]); fv = np.sign(fv) * np.sqrt(np.abs(fv))
    return fv / (np.linalg.norm(fv) + 1e-12)


FV = np.stack([fisher(f) for f in frames]).astype(np.float32)
Z = PCA(256, random_state=0).fit_transform(FV).astype(np.float32)
assert np.isfinite(Z).all() and len(Z) == len(tr) + len(te)
np.save(os.path.join(HERE, "_XV_all.npy"), Z); print("FV view", FV.shape, "->", Z.shape)
