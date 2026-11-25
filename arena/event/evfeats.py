"""EV block: event timing + spectral concentration, computed from cached log-mel frames (<feat_dir>/frames/<id>.npy).
Motivated by listening: C03 = fast burst of broadband hits vs slow, ringing, narrow-peaked metallic hits."""
import os, numpy as np
from scipy.signal import find_peaks
SR, HOP = 22050, 512; FPS = SR / HOP

def ev_one(fp):
    M = np.load(fp).astype(np.float32)[:, :128]            # (T,128) log-mel dB
    M = M - M.max(); T = len(M)
    pw = 10 ** (M / 10); e = 10 * np.log10(pw.sum(1) + 1e-12); e -= e.max()
    act = e > -40
    # onset strength: half-wave rectified spectral flux
    flux = np.r_[0, np.maximum(np.diff(M, axis=0), 0).mean(1)]
    pk, _ = find_peaks(flux, height=np.percentile(flux, 75) + 1e-6, distance=2, prominence=flux.std() * .5 + 1e-6)
    pk = pk[e[pk] > -30]
    ioi = np.diff(pk) / FPS if len(pk) > 1 else np.array([0.])
    dur = T / FPS
    f = [len(pk), len(pk) / max(dur, .1), np.median(ioi), ioi.std() / (ioi.mean() + 1e-6), (ioi < .15).mean(),
         (ioi > .5).mean(), np.log1p(ioi.max()), act.mean(),
         # longest active run vs gaps (burst-then-silence vs continuous)
         ]
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, act.astype(int), 0])))[::2] / FPS if act.any() else np.array([0.])
    f += [np.log1p(runs.max()), len(runs) / max(dur, .1), np.log1p(np.median(runs))]
    # decay after each event: frames until energy drops 20 dB below the event peak (ringing vs dry)
    dec = []
    for p in pk[:30]:
        after = np.flatnonzero(e[p:] < e[p] - 20)
        dec.append((after[0] if len(after) else T - p) / FPS)
    dec = np.array(dec) if dec else np.array([0.])
    f += [np.log1p(np.median(dec)), np.log1p(dec.max())]
    # spectral concentration on active frames and on event-peak frames
    def conc(S):
        s = S.mean(0) if S.ndim == 2 else S; sdb = 10 * np.log10(s + 1e-12); sdb -= sdb.max()
        p = s / s.sum(); ent = -(p * np.log(p + 1e-12)).sum() / np.log(len(p))
        cs = np.cumsum(np.sort(p)[::-1]); top = [cs[3], cs[11]]
        width6 = (sdb > -6).mean(); width20 = (sdb > -20).mean()
        pks, pr = find_peaks(sdb, prominence=6); npk = len(pks); mpr = pr['prominences'].max() if npk else 0.
        cen = (p * np.arange(len(p))).sum(); spread = np.sqrt((p * (np.arange(len(p)) - cen) ** 2).sum())
        return [ent, *top, width6, width20, npk, mpr, cen / 128, spread / 128]
    A = pw[act] if act.sum() else pw
    E = pw[pk] if len(pk) else A
    # per-frame concentration statistics (is energy piled in one place frame by frame?)
    pf = A / A.sum(1, keepdims=True); fent = -(pf * np.log(pf + 1e-12)).sum(1) / np.log(128)
    fpeak = 10 * np.log10(A.max(1) / (np.median(A, 1) + 1e-12))
    # stability of the dominant band (ringing tone keeps same peak bin)
    am = A.argmax(1); stab = (np.abs(np.diff(am)) <= 2).mean() if len(am) > 1 else 1.
    f += conc(A) + conc(E) + [fent.mean(), fent.std(), np.percentile(fent, 10), fpeak.mean(), fpeak.std(), stab, am.std() / 128]
    return np.nan_to_num(np.array(f, np.float32), posinf=0, neginf=0)

_C = {}
def ev_block(ids, feat_dir):
    out = []
    for i in ids:
        k = (os.path.abspath(feat_dir), i)
        if k not in _C: _C[k] = ev_one(os.path.join(feat_dir, "frames", i + ".npy"))
        out.append(_C[k])
    return np.vstack(out)
