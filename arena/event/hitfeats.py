"""HIT block (v2 of evfeats): strong-hit timing and per-hit character, from the TRIMMED log-mel frames.
A hit = local max of frame energy that rises >= RISE dB within the previous 3 frames and lies within 25 dB of
the clip max; peaks closer than ~70 ms are merged, so ringing tails do not create false hits.
If given a *_pcen feat dir, reads the matching *_trim dir (real dB levels are needed for the rise test)."""
import os, numpy as np
from scipy.signal import find_peaks
FPS = 22050 / 512; RISE = 10.0

def trim_dir(feat_dir):
    d, b = os.path.split(os.path.abspath(feat_dir).rstrip("\/"))
    return os.path.join(d, b.replace("pcen", "trim")) if "pcen" in b else feat_dir

def hits(M):
    pw = 10 ** (M / 10); e = 10 * np.log10(pw.sum(1) + 1e-12); e -= e.max()
    T = len(e); rise = e - np.array([e[max(0, t - 3):t].min() if t else e[0] for t in range(T)])
    pk, _ = find_peaks(np.r_[-99, e, -99], distance=3); pk = pk - 1
    pk = pk[(pk >= 0) & (pk < T)]
    ok = [p for p in pk if e[p] > -25 and rise[max(0, p - 1):p + 1].max() >= RISE]
    return np.array(ok, int), e, pw

def hit_one(fp):
    M = np.load(fp).astype(np.float32)[:, :128]; T = len(M); dur = T / FPS
    pk, e, pw = hits(M); n = len(pk)
    ev = [q for k, q in enumerate(pk) if k == 0 or q - pk[k - 1] > int(.3 * FPS)]   # events: hits merged within 0.3 s
    flux = np.r_[0, np.maximum(np.diff(M, axis=0), 0).mean(1)]; act = e > -30
    fp, _ = find_peaks(flux, distance=2, prominence=np.percentile(flux, 90) * .5 + 1e-6); fp = fp[act[fp]]
    fast = len(fp) / max(act.sum() / FPS, .05)                                       # onset rate inside the sound
    gaps = np.diff(pk) / FPS if n > 1 else np.array([dur])
    tpos = pk / max(T - 1, 1) if n else np.array([.5])
    dec = []
    for p in pk[:40]:
        a = np.flatnonzero(e[p:] < e[p] - 20); dec.append((a[0] if len(a) else T - p) / FPS)
    dec = np.array(dec) if dec else np.array([dur])
    S = pw[pk].mean(0) if n else pw.mean(0); p = S / S.sum()
    ent = -(p * np.log(p + 1e-12)).sum() / np.log(128)
    sdb = 10 * np.log10(S + 1e-12); sdb -= sdb.max(); npk = len(find_peaks(sdb, prominence=6)[0])
    return np.array([np.log1p(len(ev)), len(ev) / max(dur, .1), fast, np.log1p(n), n / max(dur, .1), np.log1p(np.median(gaps)), gaps.std() / (gaps.mean() + 1e-6),
                     (gaps < .15).mean(), tpos.std(), np.log1p(np.median(dec)), ent, npk, (sdb > -6).mean()], np.float32)

_C = {}
def hit_block(ids, feat_dir):
    td = trim_dir(feat_dir); out = []
    for i in ids:
        k = (td, i)
        if k not in _C: _C[k] = hit_one(os.path.join(td, "frames", i + ".npy"))
        out.append(_C[k])
    return np.nan_to_num(np.vstack(out))
