"""Recording-chain features: traces of how a file was recorded, encoded and
edited (not what it sounds like). Uploaders tend to reuse equipment and editing
habits across many sounds of the same kind, so these can link related clips.

All computed from the raw 16-bit samples of the competition audio.
"""
from __future__ import annotations

import numpy as np
import soundfile as sf
from scipy.signal import welch


def chain_features(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="int16", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1).astype(np.int16)
    xi = x.astype(np.int64)
    xf = xi.astype(np.float64)
    n = len(xi)
    absx = np.abs(xf)
    peak = absx.max() + 1e-9
    rms = np.sqrt(np.mean(xf ** 2)) + 1e-9
    nz = absx > 0

    # where the signal starts/ends (relative to 1% of peak) and exact digital silence
    above = np.flatnonzero(absx > 0.01 * peak)
    lead = (above[0] if len(above) else n) / sr
    trail = ((n - 1 - above[-1]) if len(above) else n) / sr
    nzi = np.flatnonzero(nz)
    zlead = (nzi[0] if len(nzi) else n) / sr
    ztrail = ((n - 1 - nzi[-1]) if len(nzi) else n) / sr

    # quantisation pattern (e.g. 8-bit sources -> multiples of 256)
    xv = xi[nz] if nz.any() else xi
    frac_odd = float(np.mean(xv % 2 != 0))
    frac_m16 = float(np.mean(xv % 16 == 0))
    frac_m256 = float(np.mean(xv % 256 == 0))
    n_unique = np.log1p(len(np.unique(xi)))

    # long-term average spectrum: band-limit cutoffs and tilt
    f, pxx = welch(xf / 32768.0, fs=sr, nperseg=min(1024, max(256, n)))
    db = 10 * np.log10(pxx + 1e-20)
    db -= db.max()
    cut = []
    for thr in (-40.0, -60.0, -80.0):
        idx = np.flatnonzero(db > thr)
        cut.append(f[idx[-1]] / (sr / 2) if len(idx) else 0.0)
    keep = f > 50
    tilt = np.polyfit(np.log(f[keep]), db[keep], 1)[0] if keep.sum() > 3 else 0.0
    hi = db[f > 0.8 * sr / 2].mean() if np.any(f > 0.8 * sr / 2) else -100.0

    # noise floor: quiet-frame level relative to the peak
    hop = 512
    frames = len(xf) // hop
    if frames >= 4:
        fr = np.sqrt(np.mean(xf[: frames * hop].reshape(frames, hop) ** 2, axis=1)) + 1e-9
        floor = 20 * np.log10(np.percentile(fr, 5) / peak)
        dyn = 20 * np.log10(np.percentile(fr, 95) / np.percentile(fr, 5))
    else:
        floor, dyn = 0.0, 0.0

    return np.array([
        np.log1p(n / sr), float(np.mean(xf)) / rms, np.log1p(peak), float(peak >= 32767),
        float(np.mean(absx >= 32000)), float(np.mean(xi == 0)),
        np.log1p(lead), np.log1p(trail), np.log1p(zlead), np.log1p(ztrail),
        frac_odd, frac_m16, frac_m256, n_unique, 20 * np.log10(rms / 32768.0),
        *cut, tilt, hi, floor, dyn,
    ], dtype=np.float32)
