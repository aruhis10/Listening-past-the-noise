"""Constant-Q and pitch features: a second, music-oriented view of each clip.

- Constant-Q spectrum: 84 semitone bins from C1 (7 octaves), dB relative to the
  clip's maximum (loudness-invariant); mean, std, p10 and p90 per bin.
- Constant-Q chroma: mean and std per pitch class.
- Pitch (librosa.yin): median and spread of log2 f0 over voiced-looking frames,
  frame-to-frame glide/vibrato, and the voiced fraction.

Only the competition audio and allowed libraries (librosa, numpy) are used.
"""
from __future__ import annotations

import warnings

import librosa
import numpy as np
import soundfile as sf

HOP = 512
N_BINS = 84
MIN_LEN = 2 ** 15  # ~1.5 s at 22.05 kHz, enough support for the lowest CQT bins


def _load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    peak = float(np.abs(y).max())
    if peak > 0:
        y = y / peak
    if len(y) < MIN_LEN:  # repeat-pad very short clips
        y = np.tile(y, int(np.ceil(MIN_LEN / max(len(y), 1))))[:MIN_LEN]
    return y, sr


def cqt_features(path: str) -> np.ndarray:
    y, sr = _load(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=librosa.note_to_hz("C1"),
                               n_bins=N_BINS, bins_per_octave=12))
        cdb = librosa.amplitude_to_db(C, ref=np.max, top_db=80.0)
        chroma = librosa.feature.chroma_cqt(C=C, sr=sr, hop_length=HOP)
        f0 = librosa.yin(y, fmin=50.0, fmax=2000.0, sr=sr, frame_length=2048, hop_length=HOP)
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
        flat = librosa.feature.spectral_flatness(y=y, n_fft=2048, hop_length=HOP)[0]
    cqt_block = np.concatenate([cdb.mean(1), cdb.std(1),
                                np.percentile(cdb, 10, axis=1), np.percentile(cdb, 90, axis=1)])
    chroma_block = np.concatenate([chroma.mean(1), chroma.std(1)])

    t = min(len(f0), len(rms), len(flat))
    f0, rms, flat = f0[:t], rms[:t], flat[:t]
    voiced = (rms > 0.1 * (rms.max() + 1e-12)) & (flat < 0.3)
    if voiced.sum() >= 3:
        lf = np.log2(f0[voiced])
        d = np.abs(np.diff(lf))
        pitch_block = np.array([np.median(lf), np.percentile(lf, 75) - np.percentile(lf, 25),
                                lf.std(), np.median(d), np.percentile(d, 90),
                                voiced.mean(), np.log1p(voiced.sum())])
    else:
        pitch_block = np.array([0.0, 0.0, 0.0, 0.0, 0.0, voiced.mean(), np.log1p(voiced.sum())])
    return np.concatenate([cqt_block, chroma_block, pitch_block]).astype(np.float32)
