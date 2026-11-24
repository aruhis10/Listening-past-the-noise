"""Shared feature extraction. Builds a feature cache for a folder of WAVs.

For every clip <id>.wav in audio_dir this writes:
  feat_dir/frames/<id>.npy : float16 array (T, 128 + 20) = [log-mel(128) | MFCC(20)] per frame
  feat_dir/clip_features.csv : one row per clip with summary statistics (~460 columns)
Frame settings: sr=22050, n_fft=2048, hop=512, 128 mel bands, fmax=11025.
"""
import os, sys, glob
import numpy as np, pandas as pd, librosa, soundfile as sf
from joblib import Parallel, delayed

SR, N_FFT, HOP, N_MELS, N_MFCC = 22050, 2048, 512, 128, 20


def _stats(name, M):
    """M: (d, T) -> mean, std, min, max, p10, p50, p90 per row."""
    out = {}
    fns = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max}
    for k, f in fns.items():
        v = f(M, axis=1)
        out.update({f"{name}_{k}_{i}": x for i, x in enumerate(v)})
    for p in (10, 50, 90):
        v = np.percentile(M, p, axis=1)
        out.update({f"{name}_p{p}_{i}": x for i, x in enumerate(v)})
    return out


def extract_one(path, frames_dir):
    cid = os.path.splitext(os.path.basename(path))[0]
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    mel = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=N_MELS)
    logmel = librosa.power_to_db(mel, ref=1.0, top_db=None)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    d1 = librosa.feature.delta(mfcc, mode="nearest")
    d2 = librosa.feature.delta(mfcc, order=2, mode="nearest")
    mag = np.sqrt(S)
    cent = librosa.feature.spectral_centroid(S=mag, sr=sr)
    bw = librosa.feature.spectral_bandwidth(S=mag, sr=sr)
    roll = librosa.feature.spectral_rolloff(S=mag, sr=sr)
    flat = librosa.feature.spectral_flatness(S=mag)
    contrast = librosa.feature.spectral_contrast(S=mag, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)
    rms = librosa.feature.rms(S=mag, frame_length=N_FFT)
    chroma = librosa.feature.chroma_stft(S=S, sr=sr)
    np.save(os.path.join(frames_dir, cid + ".npy"),
            np.vstack([logmel, mfcc]).T.astype(np.float16))
    f = {"id": cid, "duration": len(y) / sr, "peak": float(np.abs(y).max()),
         "clip_frac": float((np.abs(y) > 0.99).mean())}
    f.update(_stats("mfcc", mfcc)); f.update(_stats("d1", d1)); f.update(_stats("d2", d2))
    sc = np.vstack([cent, bw, roll, flat, zcr, rms])
    f.update(_stats("spec", sc)); f.update(_stats("contrast", contrast))
    f.update({f"chroma_mean_{i}": v for i, v in enumerate(chroma.mean(1))})
    # coarse log-mel band means (32 bands) for a spectral envelope
    lm32 = logmel.reshape(32, 4, -1).mean(1)
    f.update({f"mel32_mean_{i}": v for i, v in enumerate(lm32.mean(1))})
    f.update({f"mel32_std_{i}": v for i, v in enumerate(lm32.std(1))})
    return f


def build_cache(audio_dir, feat_dir, n_jobs=8):
    frames_dir = os.path.join(feat_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
    rows = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(extract_one)(p, frames_dir) for p in paths)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(feat_dir, "clip_features.csv"), index=False)
    return df


if __name__ == "__main__":
    build_cache(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
