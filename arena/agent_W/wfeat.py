"""Window-level feature extraction (Agent W)."""
import os
import numpy as np
from scipy.fft import dct


def _delta(X):
    if len(X) < 3:
        return np.zeros_like(X)
    return np.gradient(X, axis=0)


def window_feats(Fm, win=64, hop=32, nb=32):
    """Fm: (T,148) frames. Returns (n_windows, D) window features, and window rel-loudness."""
    Fm = Fm.astype(np.float32)
    T = len(Fm)
    M = Fm[:, :128]
    M = M - M.max()
    M = np.maximum(M, -80.0)
    Mb = M.reshape(T, nb, 128 // nb).mean(2)
    C = Fm[:, 128:148].copy()
    E = M.mean(1)
    Emax = E.max()
    dC = _delta(C)
    ddC = _delta(dC)
    # clip-level context
    ctx = np.concatenate([[np.log(T * 512 / 22050.0)], Mb.mean(0), Mb.std(0)])
    if T <= win:
        starts = [0]
    else:
        starts = list(range(0, T - win + 1, hop))
        if starts[-1] + win < T:
            starts.append(T - win)
    out, loud = [], []
    for s in starts:
        sl = slice(s, s + win)
        P = Mb[sl]; c = C[sl]; d = dC[sl]; dd = ddC[sl]; e = E[sl]
        n = len(P)
        Pl = P - P.max()  # window-normalised shape
        # 2-D DCT of the patch, resampled to fixed 16 time steps
        if n >= 2:
            idx = np.linspace(0, n - 1, 16)
            Pr = np.array([np.interp(idx, np.arange(n), P[:, b]) for b in range(nb)]).T
        else:
            Pr = np.repeat(P, 16, axis=0)
        D2 = dct(dct(Pr, axis=0, norm='ortho'), axis=1, norm='ortho')[:6, :10].ravel()
        flux = np.maximum(np.diff(P, axis=0), 0).sum(1) if n > 1 else np.zeros(1)
        f = np.concatenate([
            P.mean(0), P.std(0), P.max(0), Pl.mean(0),
            c.mean(0), c.std(0), np.abs(d).mean(0), d.std(0), dd.std(0),
            D2,
            [e.mean() - Emax, e.std(), e.max() - e.min(), flux.mean(), flux.std(), np.log(n),
             np.mean(e > e.max() - 10)],
        ])
        out.append(f); loud.append(e.max() - Emax)
    W = np.array(out, dtype=np.float32)
    ctxr = np.repeat(ctx[None].astype(np.float32), len(W), 0)
    return np.hstack([W, ctxr]), np.array(loud, np.float32)
