"""Spherical k-means features on PCA-whitened log-mel patches (unsupervised feature learning).

The method follows Dieleman & Schrauwen (2013), Stowell & Plumbley (2014, bird sounds) and
Salamon & Bello (2015, urban sounds):

1. Log-mel spectrogram per clip (40 bands, 46 ms window, 23 ms hop), in dB relative to the
   clip's loudest bin, floored at -80 dB.
2. Patches of W consecutive frames (W=8, about 190 ms), flattened to 40*W numbers.
3. PCA whitening keeping 99% of the variance, fitted on patches of training clips.
4. Spherical k-means (K unit-length centroids, cosine assignment) on unit-normalised
   whitened patches of training clips. No labels are used anywhere.
5. Encoding: cosine similarity of each patch to every centroid, then the "triangle"
   activation relu(s - mean(s)) (Coates, Lee & Ng 2011), pooled over the clip by mean and
   95th percentile, giving 2*K numbers per clip.

Only the competition audio is used, with allowed libraries (numpy, scipy, librosa, soundfile,
joblib, pandas). The output has the format run.py --extra expects.

    python -I tools/skm_features.py --data data --out cache/skm_w8_k1024.joblib
"""
import argparse
import os
import time

import joblib
import librosa
import numpy as np
import pandas as pd
import scipy.sparse as sp
import soundfile as sf
from joblib import Parallel, delayed

SR, N_FFT, HOP, N_MELS = 22050, 1024, 512, 40

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="cache/skm_w8_k1024.joblib")
ap.add_argument("--width", type=int, default=8, help="frames per patch")
ap.add_argument("--k", type=int, default=1024, help="number of centroids")
ap.add_argument("--step", type=int, default=2, help="hop between encoded patches, in frames")
ap.add_argument("--per-clip", type=int, default=40, help="training patches sampled per clip")
ap.add_argument("--iters", type=int, default=25)
ap.add_argument("--var", type=float, default=0.99, help="PCA variance kept")
ap.add_argument("--n-jobs", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
W = a.width


def logmel(path):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    assert sr == SR, (path, sr)
    if len(y) < N_FFT:
        y = np.tile(y, int(np.ceil(N_FFT / max(len(y), 1))))[:N_FFT]
    M = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0)
    return librosa.power_to_db(M, ref=np.max, top_db=80.0).astype(np.float32)  # (40, T)


def patches(L, step):
    if L.shape[1] < W:  # very short clip: repeat it until one patch fits
        L = np.tile(L, (1, int(np.ceil(W / L.shape[1]))))
    P = np.lib.stride_tricks.sliding_window_view(L, W, axis=1)  # (40, n, W)
    P = P.transpose(1, 2, 0).reshape(P.shape[1], W * N_MELS)    # frame-major patches
    return P[::step]


t0 = time.time()
train = pd.read_csv(os.path.join(a.data, "train.csv"), dtype={"id": str})
test = pd.read_csv(os.path.join(a.data, "test.csv"), dtype={"id": str})
root = os.path.join(a.data, "audio", "audio")
paths = ([os.path.join(root, "train", i + ".wav") for i in train["id"]]
         + [os.path.join(root, "test", i + ".wav") for i in test["id"]])
mels = Parallel(n_jobs=a.n_jobs, batch_size=16)(delayed(logmel)(p) for p in paths)
ntr = len(train)
print(f"[skm] log-mel for {len(mels)} clips, {sum(m.shape[1] for m in mels)} frames ({time.time() - t0:.0f}s)",
      flush=True)

# Dictionary learning on training clips only (no labels).
rng = np.random.default_rng(a.seed)
pool = []
for L in mels[:ntr]:
    P = patches(L, 1)
    pool.append(P[rng.choice(len(P), min(a.per_clip, len(P)), replace=False)])
pool = np.vstack(pool).astype(np.float64)
mu = pool.mean(0)
ev, V = np.linalg.eigh(np.cov(pool - mu, rowvar=False))
ev, V = ev[::-1], V[:, ::-1]
d = int(np.searchsorted(np.cumsum(ev) / ev.sum(), a.var) + 1)
Wm = (V[:, :d] / np.sqrt(ev[:d] + ev[d - 1])).astype(np.float32)  # regularised whitening
mu = mu.astype(np.float32)
Z = (pool.astype(np.float32) - mu) @ Wm
Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
print(f"[skm] {len(Z)} training patches, PCA keeps {d} of {W * N_MELS} dims ({time.time() - t0:.0f}s)", flush=True)

D = Z[rng.choice(len(Z), a.k, replace=False)].copy()
for it in range(a.iters):
    lab = np.concatenate([(Z[s:s + 50000] @ D.T).argmax(1) for s in range(0, len(Z), 50000)])
    A = sp.csr_matrix((np.ones(len(Z), np.float32), (lab, np.arange(len(Z)))), shape=(a.k, len(Z)))
    newD = np.asarray(A @ Z)
    cnt = np.bincount(lab, minlength=a.k)
    empty = np.flatnonzero(cnt == 0)
    newD[empty] = Z[rng.choice(len(Z), len(empty), replace=False)]
    D = newD / (np.linalg.norm(newD, axis=1, keepdims=True) + 1e-8)
    if it % 5 == 4 or it == a.iters - 1:
        print(f"[skm] iter {it + 1}: {len(empty)} empty clusters, smallest {cnt[cnt > 0].min()}, "
              f"largest {cnt.max()} ({time.time() - t0:.0f}s)", flush=True)
D = D.astype(np.float32)


def encode(L):
    P = patches(L, a.step)
    Zc = (P - mu) @ Wm
    Zc /= np.linalg.norm(Zc, axis=1, keepdims=True) + 1e-8
    S = Zc @ D.T
    Fa = np.maximum(S - S.mean(1, keepdims=True), 0)
    return np.concatenate([Fa.mean(0), np.percentile(Fa, 95, axis=0)]).astype(np.float32)


X = np.stack([encode(L) for L in mels])
assert np.isfinite(X).all()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
joblib.dump(dict(train_ids=train["id"].tolist(), test_ids=test["id"].tolist(), Xtr=X[:ntr], Xte=X[ntr:],
                 info=dict(width=W, k=a.k, step=a.step, pca_dims=d, n_mels=N_MELS, hop=HOP, n_fft=N_FFT)),
            a.out)
print(f"[skm] wrote {a.out}: train {X[:ntr].shape}, test {X[ntr:].shape} ({time.time() - t0:.0f}s)")
