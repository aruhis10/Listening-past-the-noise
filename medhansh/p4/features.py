"""Hand-crafted audio features (librosa) and bag-of-frames features.

Rule compliance: only the competition audio is used. No pretrained models or
embeddings and no neural networks. The bag-of-frames block uses k-means and a
Gaussian mixture over frame features, which the rules explicitly allow.
"""
from __future__ import annotations

import warnings

import librosa
import numpy as np
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture

FEATURE_VERSION = "v2"
N_FFT = 2048
HOP = 512
N_MFCC = 40
N_MELS = 64
N_FRAME_DIMS = 40          # 20 MFCC + 20 delta per frame for the codebook
MAX_FRAMES_PER_CLIP = 200  # frames kept per clip for codebook fitting


def _stats7(m: np.ndarray) -> np.ndarray:
    """(d, T) -> (7d,): mean, std, min, max, p10, p50, p90 per row."""
    return np.concatenate([m.mean(1), m.std(1), m.min(1), m.max(1),
                           *np.percentile(m, [10, 50, 90], axis=1)])


def _stats2(m: np.ndarray) -> np.ndarray:
    return np.concatenate([m.mean(1), m.std(1)])


def _contrast_bands(sr: int) -> int:
    # librosa requires fmin * 2**(n_bands-1) < sr/2 with fmin=200.
    return int(max(1, min(6, np.floor(np.log2(sr / 400.0 - 1e-9)) + 1)))


MOD_EDGES_HZ = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def _modulation(logmel: np.ndarray, frame_rate: float, n_groups: int = 8) -> np.ndarray:
    """Share of envelope-modulation energy per band group and modulation band.

    Loudness-invariant: each group's spectrum is normalised to sum to one.
    """
    n_bins = len(MOD_EDGES_HZ) - 1
    out = np.zeros((n_groups, n_bins))
    t = logmel.shape[1]
    if t >= 8:
        freqs = np.fft.rfftfreq(t, d=1.0 / frame_rate)
        win = np.hanning(t)
        for g, band in enumerate(np.array_split(logmel, n_groups, axis=0)):
            env = band.mean(0)
            spec = np.abs(np.fft.rfft((env - env.mean()) * win)) ** 2
            total = spec[1:].sum() + 1e-12
            for b in range(n_bins):
                m = (freqs >= MOD_EDGES_HZ[b]) & (freqs < MOD_EDGES_HZ[b + 1])
                out[g, b] = spec[m].sum() / total if m.any() else 0.0
    return out.ravel()


def _temporal(rms: np.ndarray, onset_env: np.ndarray, sr: int) -> np.ndarray:
    """Onset rate, envelope periodicity, attack position and dynamics."""
    frame_rate = sr / HOP
    r = rms.ravel()
    r_db = 20 * np.log10(r + 1e-8)
    dur = max(len(r) / frame_rate, 1e-3)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr,
                                        hop_length=HOP, units="frames")
    e = r - r.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = int(0.1 * frame_rate), min(len(ac) - 1, int(2.0 * frame_rate))
    if hi > lo:
        ac_max, ac_lag = float(ac[lo:hi].max()), (lo + int(ac[lo:hi].argmax())) / frame_rate
    else:
        ac_max, ac_lag = 0.0, 0.0
    sd = float(r_db.std())
    if sd > 1e-6:
        z = (r_db - r_db.mean()) / sd
        skew, kurt = float((z ** 3).mean()), float((z ** 4).mean() - 3.0)
    else:
        skew = kurt = 0.0
    return np.array([
        len(onsets) / dur, np.log1p(len(onsets)), ac_max, ac_lag,
        r.argmax() / max(len(r) - 1, 1),                 # where the peak sits
        float((r_db > r_db.max() - 20).mean()),          # active fraction
        skew, kurt, sd, float(np.percentile(r_db, 95) - np.percentile(r_db, 5)),
    ])


def load_audio(path: str) -> tuple[np.ndarray, int]:
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def clip_features(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (feature vector, frame matrix (T, N_FRAME_DIMS)) for one clip."""
    y, sr = load_audio(path)
    duration = len(y) / sr
    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))
    peak = float(np.abs(y).max())
    yn = y / peak if peak > 0 else y

    S = np.abs(librosa.stft(yn, n_fft=N_FFT, hop_length=HOP))
    P = S ** 2
    mel = librosa.feature.melspectrogram(S=P, sr=sr, n_mels=N_MELS)
    logmel = librosa.power_to_db(mel + 1e-10)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=N_MFCC)
    T = mfcc.shape[1]
    if T >= 3:
        width = min(9, T if T % 2 == 1 else T - 1)
        d1 = librosa.feature.delta(mfcc, width=width, order=1, mode="nearest")
        d2 = librosa.feature.delta(mfcc, width=width, order=2, mode="nearest")
    else:
        d1 = np.zeros_like(mfcc)
        d2 = np.zeros_like(mfcc)

    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr)
    flatness = librosa.feature.spectral_flatness(S=S)
    zcr = librosa.feature.zero_crossing_rate(yn, frame_length=N_FFT, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)
    onset_env = librosa.onset.onset_strength(S=logmel, sr=sr)
    onset = onset_env[None, :]
    scal = [centroid, bandwidth, rolloff, flatness, zcr, rms, onset]
    t_min = min(a.shape[1] for a in scal)
    scal = np.vstack([a[:, :t_min] for a in scal])
    scal = np.vstack([scal[:3] / (sr / 2.0), scal[3:]])  # make Hz features sr-free

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        contrast = librosa.feature.spectral_contrast(
            S=S, sr=sr, n_bands=_contrast_bands(sr))
        chroma = librosa.feature.chroma_stft(S=P, sr=sr)

    # Coarse temporal envelope: first 13 MFCC means over three equal segments.
    seg = np.concatenate([s.mean(1) if s.shape[1] else np.zeros(13)
                          for s in np.array_split(mfcc[:13], 3, axis=1)])

    rms_flat = rms.ravel()
    silent_frac = float((rms_flat < 0.1 * (rms_flat.max() + 1e-12)).mean())
    crest = peak / (float(np.sqrt(np.mean(y ** 2))) + 1e-12)
    glob = np.array([duration, np.log1p(duration), silent_frac, np.log1p(crest)])

    # Loudness-normalised spectral shape (each frame relative to its own mean level)
    # and robust per-band level percentiles.
    shape = logmel - logmel.mean(0, keepdims=True)
    mel_pct = np.concatenate(np.percentile(logmel, [10, 90], axis=1))

    vec = np.concatenate([
        _stats7(mfcc), _stats2(d1), _stats2(d2), _stats2(logmel),
        _stats7(scal), _stats2(contrast), _stats2(chroma), seg, glob,
        _stats2(shape), mel_pct,
        _modulation(logmel, sr / HOP), _temporal(rms, onset_env, sr),
    ]).astype(np.float32)

    frames = np.vstack([mfcc[:20], d1[:20]]).T.astype(np.float32)
    if len(frames) > MAX_FRAMES_PER_CLIP:
        idx = np.linspace(0, len(frames) - 1, MAX_FRAMES_PER_CLIP).astype(int)
        frames = frames[idx]
    return vec, frames


def _safe(path: str):
    try:
        return clip_features(path)
    except Exception as exc:  # keep going; the row becomes NaN
        print(f"[features] failed on {path}: {exc!r}")
        return None


def extract_all(paths: list[str], n_jobs: int = -1):
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_safe)(p) for p in paths)
    dim = next(o[0].shape[0] for o in out if o is not None)
    X = np.full((len(paths), dim), np.nan, dtype=np.float32)
    frames = []
    for i, o in enumerate(out):
        if o is None:
            frames.append(np.zeros((0, N_FRAME_DIMS), np.float32))
        else:
            X[i] = o[0]
            frames.append(o[1])
    return X, frames


def fisher_vectors(frames_list, k: int = 32, seed: int = 0, fit_frames=None,
                   max_frames: int = 200_000) -> np.ndarray:
    """Improved Fisher vectors (mean and variance gradients of a diagonal GMM over
    standardised frames), with power and L2 normalisation. The GMM is fitted on
    `fit_frames` (default: all of frames_list), without labels."""
    src = fit_frames if fit_frames is not None else frames_list
    F = np.vstack([f for f in src if len(f)])
    rng = np.random.default_rng(seed)
    if len(F) > max_frames:
        F = F[rng.choice(len(F), max_frames, replace=False)]
    mu, sd = F.mean(0), F.std(0) + 1e-6
    gmm = GaussianMixture(k, covariance_type="diag", random_state=seed, max_iter=200,
                          reg_covar=1e-4).fit((F - mu) / sd)
    w, m, s = gmm.weights_, gmm.means_, np.sqrt(gmm.covariances_)
    d = F.shape[1]
    out = np.zeros((len(frames_list), 2 * k * d), np.float32)
    for i, f in enumerate(frames_list):
        if not len(f):
            continue
        x = (f - mu) / sd
        g = gmm.predict_proba(x)                              # (T, k)
        z = (x[:, None, :] - m[None]) / s[None]               # (T, k, d)
        t = len(x)
        u = np.einsum("tk,tkd->kd", g, z) / (t * np.sqrt(w))[:, None]
        v = np.einsum("tk,tkd->kd", g, z ** 2 - 1) / (t * np.sqrt(2 * w))[:, None]
        fv = np.concatenate([u.ravel(), v.ravel()])
        fv = np.sign(fv) * np.sqrt(np.abs(fv))
        out[i] = fv / (np.linalg.norm(fv) + 1e-12)
    return out


class FrameCodebook:
    """k-means histogram + mean GMM posterior over standardised frames."""

    def __init__(self, k_means: int = 64, k_gmm: int = 32, seed: int = 0,
                 max_frames: int = 200_000):
        self.k_means, self.k_gmm, self.seed, self.max_frames = k_means, k_gmm, seed, max_frames

    def fit(self, frames_list):
        F = np.vstack([f for f in frames_list if len(f)])
        rng = np.random.default_rng(self.seed)
        if len(F) > self.max_frames:
            F = F[rng.choice(len(F), self.max_frames, replace=False)]
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-6
        Fs = (F - self.mu) / self.sd
        self.km = MiniBatchKMeans(self.k_means, random_state=self.seed, n_init=3,
                                  batch_size=4096).fit(Fs)
        self.gmm = GaussianMixture(self.k_gmm, covariance_type="diag",
                                   random_state=self.seed, max_iter=200).fit(Fs)
        return self

    def transform(self, frames_list) -> np.ndarray:
        out = np.zeros((len(frames_list), self.k_means + self.k_gmm), np.float32)
        for i, f in enumerate(frames_list):
            if not len(f):
                continue
            fs = (f - self.mu) / self.sd
            out[i, :self.k_means] = np.bincount(
                self.km.predict(fs), minlength=self.k_means) / len(fs)
            out[i, self.k_means:] = self.gmm.predict_proba(fs).mean(0)
        return out
