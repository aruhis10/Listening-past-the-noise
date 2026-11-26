"""Extended feature table for the tree models: F's blocks (original frames) + PCEN band statistics + HIT block +
raw-audio properties. Dir routing: given the ORIGINAL feat_dir, finds the matching *_trim / *_pcen caches."""
import os, sys, hashlib, numpy as np, pandas as pd, soundfile as sf, librosa
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); ARENA = os.path.dirname(HERE); ROOT = os.path.dirname(ARENA)
sys.path.insert(0, os.path.join(ARENA, "agent_F")); sys.path.insert(0, os.path.join(ARENA, "event"))
import feats as FF, hitfeats
CACHE = os.path.join(HERE, "_cache"); os.makedirs(CACHE, exist_ok=True)

def variant_dir(feat_dir, kind):           # kind in {"trim","pcen"}
    a = os.path.abspath(feat_dir)
    if a == os.path.abspath(os.path.join(ARENA, "sandbox", "features")): return os.path.join(ARENA, "prep", "sandbox_" + kind)
    d, b = os.path.split(a)
    if b == "features" and os.path.basename(d) == "holdout_pool": return os.path.join(d, "features_" + kind)
    if b == "features": return os.path.join(os.path.dirname(d), os.path.basename(d) + "_" + kind)   # work/x/features -> work/x_kind
    raise ValueError(f"no {kind} dir for {feat_dir}")

def pcen_stats(fp):
    M = np.load(fp).astype(np.float32)[:, :128]; B = M.reshape(len(M), 16, 8).mean(2); e = M.mean(1)
    d = np.abs(np.diff(B, axis=0)).mean(0) if len(B) > 1 else np.zeros(16)
    return np.concatenate([B.mean(0), B.std(0), np.percentile(B, 90, 0), d, [e.std(), np.percentile(e, 90) - np.percentile(e, 10), (e > e.max() - 20).mean()]])

def props(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2 + 1e-12
    fr = np.fft.rfftfreq(2048, 1 / sr); spec = S.mean(1); db = 10 * np.log10(spec / spec.max())
    rms = np.sqrt(S.sum(0)); rdb = 20 * np.log10(rms / rms.max() + 1e-9); act = rdb > -40
    on = librosa.onset.onset_detect(y=y, sr=sr, hop_length=512, units="time")
    return [fr[np.where(db > -50)[0].max()], spec[fr < 150].sum() / spec.sum(), spec[fr > 6000].sum() / spec.sum(),
            (fr * spec).sum() / spec.sum(), len(on) / max(len(y) / sr, .1), rdb[act].std() if act.sum() > 1 else 0,
            float(librosa.feature.spectral_flatness(S=np.sqrt(S)).mean()), act.mean(), (y == 0).mean()]

def _cached_rows(tag, ids, paths, fn, n_jobs=6):
    key = hashlib.md5(("|".join(paths)).encode()).hexdigest()[:12]; f = os.path.join(CACHE, f"{tag}_{key}.npy")
    if os.path.exists(f): return np.load(f)
    X = np.array(Parallel(n_jobs=n_jobs, batch_size=16)(delayed(fn)(p) for p in paths), np.float64); np.save(f, X); return X

def table(ids, audio_dir, feat_dir):
    ids = list(ids); b = FF.blocks(ids, audio_dir, feat_dir, n_jobs=2)
    parts, names = [], []
    for k in ["CLIP", "D", "MOD", "MF40", "TEMP", "HP"]:
        parts.append(b[k]); names += [f"{k}_{c}" for c in (b["CLIP_cols"] if k == "CLIP" else range(b[k].shape[1]))]
    pd_ = variant_dir(feat_dir, "pcen"); td = variant_dir(feat_dir, "trim")
    P = _cached_rows("pcen", ids, [os.path.join(pd_, "frames", i + ".npy") for i in ids], pcen_stats); parts.append(P); names += [f"PCEN_{j}" for j in range(P.shape[1])]
    H = hitfeats.hit_block(ids, td); parts.append(H); names += [f"HIT_{j}" for j in range(H.shape[1])]
    A = _cached_rows("props", ids, [os.path.join(audio_dir, i + ".wav") for i in ids], props); parts.append(A); names += [f"PROP_{j}" for j in range(A.shape[1])]
    return np.nan_to_num(np.hstack(parts)), names
