"""Preprocessing variant of arena/featurize.py: trim leading/trailing silence (top_db) and repeat-pad short clips
to MIN_S seconds BEFORE extracting the identical feature set. Same output layout (clip_features.csv + frames/).
Usage: python arena/prep/featurize_trim.py AUDIO_DIR FEAT_DIR [n_jobs] [top_db] [min_s]
"""
import os, sys, glob
import numpy as np, pandas as pd, soundfile as sf, librosa
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import featurize as F  # noqa  (arena/featurize.py)


def preprocess(y, sr, top_db, min_s):
    if len(y) > 2048:
        yt, _ = librosa.effects.trim(y, top_db=top_db, frame_length=2048, hop_length=512)
        if len(yt) >= 2048:
            y = yt
    n = int(min_s * sr)
    if 0 < len(y) < n:
        y = np.tile(y, int(np.ceil(n / len(y))))[:n]
    return y


def extract_one(path, frames_dir, top_db, min_s):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    y = preprocess(y, sr, top_db, min_s)
    tmp_sf_read = sf.read
    try:  # reuse F.extract_one unchanged by feeding it the preprocessed signal
        sf.read = lambda p, dtype=None: (y, sr)
        return F.extract_one(path, frames_dir)
    finally:
        sf.read = tmp_sf_read


if __name__ == "__main__":
    audio_dir, feat_dir = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    top_db = float(sys.argv[4]) if len(sys.argv) > 4 else 40
    min_s = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    frames_dir = os.path.join(feat_dir, "frames"); os.makedirs(frames_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
    rows = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(extract_one)(p, frames_dir, top_db, min_s) for p in paths)
    pd.DataFrame(rows).to_csv(os.path.join(feat_dir, "clip_features.csv"), index=False)
    print(f"wrote {len(rows)} clips to {feat_dir}")
