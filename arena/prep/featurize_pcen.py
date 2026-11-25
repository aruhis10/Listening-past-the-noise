"""PCEN 'filter' variant of a frame cache: per-channel energy normalisation (adaptive per-band gain) of the
cached log-mel, which suppresses steady background / channel colouring and sharpens onsets.
Reads <src>/frames/*.npy (log-mel dB, ref=1.0, from trimmed audio), writes <dst>/frames/*.npy with the same
(T,148) layout [PCEN in dB | 20 DCT coefs], and copies clip_features.csv.
Usage: python arena/prep/featurize_pcen.py SRC_FEAT_DIR DST_FEAT_DIR [n_jobs]"""
import os, sys, glob, shutil, numpy as np, librosa
from scipy.fft import dct
from joblib import Parallel, delayed

def pcen_frames(M_db):
    S = 10 ** (M_db.T.astype(np.float64) / 10)                # (128,T) mel power
    P = librosa.pcen(S * (2 ** 31), sr=22050, hop_length=512, time_constant=0.4, gain=0.98, bias=2, power=0.5)
    L = 20 * np.log10(P + 1e-3)                                # dB-like so downstream relative thresholds work
    mf = dct(L, type=2, axis=0, norm="ortho")[:20]
    return np.vstack([L, mf]).T.astype(np.float16)

def one(src, dst):
    M = np.load(src).astype(np.float32)[:, :128]
    np.save(dst, pcen_frames(M))

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]; nj = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(os.path.join(dst, "frames"), exist_ok=True)
    fs = sorted(glob.glob(os.path.join(src, "frames", "*.npy")))
    Parallel(n_jobs=nj, batch_size=64)(delayed(one)(f, os.path.join(dst, "frames", os.path.basename(f))) for f in fs)
    shutil.copy(os.path.join(src, "clip_features.csv"), os.path.join(dst, "clip_features.csv"))
    print(f"wrote {len(fs)} PCEN frame files to {dst}")
