"""Band-limited variant of arena/featurize.py (fix for the muffled-clip weak spot: ~26% of train / 30% of test have
bandwidth < 8 kHz and score 0.75 vs 0.86). Low-pass the audio at FC Hz (8th-order Butterworth, zero phase) and
compute the 128 mel bands over 0..FC instead of 0..11025, so muffled and full-band recordings of the same sound get
comparable features. Same output layout as featurize.py, so agent F's feature blocks work unchanged.
Usage: python arena/prep/featurize_lp.py AUDIO_DIR FEAT_DIR [n_jobs] [fc]"""
import os, sys, glob
import numpy as np, pandas as pd, soundfile as sf, librosa
from scipy.signal import butter, sosfiltfilt
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import featurize as F  # noqa  (arena/featurize.py)


def extract_one(path, frames_dir, fc):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if len(y) > 64:
        y = sosfiltfilt(butter(8, fc, btype="low", fs=sr, output="sos"), y).astype(np.float32)
    mel0, read0 = librosa.feature.melspectrogram, sf.read
    try:  # reuse F.extract_one unchanged: feed it the filtered signal and cap the mel range at fc
        librosa.feature.melspectrogram = lambda *a, **k: mel0(*a, **{**k, "fmax": fc})
        sf.read = lambda p, dtype=None: (y, sr)
        return F.extract_one(path, frames_dir)
    finally:
        librosa.feature.melspectrogram, sf.read = mel0, read0


if __name__ == "__main__":
    audio_dir, feat_dir = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    fc = float(sys.argv[4]) if len(sys.argv) > 4 else 4000.0
    frames_dir = os.path.join(feat_dir, "frames"); os.makedirs(frames_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
    rows = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(extract_one)(p, frames_dir, fc) for p in paths)
    pd.DataFrame(rows).to_csv(os.path.join(feat_dir, "clip_features.csv"), index=False)
    print(f"wrote {len(rows)} clips to {feat_dir} (low-pass {fc:g} Hz)")
