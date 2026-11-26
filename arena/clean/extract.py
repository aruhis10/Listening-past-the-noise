"""Clean feature extraction following noise_pipeline_explanation.md (sec. 3-7), plus two optional column groups:
  X_MOD : modulation spectrum + temporal envelope (fix #1)      X_BW : recording-bandwidth features (fix #9)
Preprocessing: mono -> 22,050 Hz -> peak-normalise -> trim (top_db 40, keep original if < n_fft left) -> pad.
--pad zero  : zero-pad to n_fft samples (friend's pipeline)    --pad repeat : tile short clips up to 1 s (fix #2)
Usage: python arena/clean/extract.py --split train|test --pad zero|repeat --jobs 6
Writes work/clean/<split>_<pad>_stats.pkl (DataFrame indexed by id) and <split>_<pad>_frames.npz ([MFCC|dMFCC] float16)."""
import os, sys, argparse, warnings, numpy as np, pandas as pd, soundfile as sf, librosa
from scipy.stats import skew, kurtosis
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SR, NFFT, HOP, NMEL, NMFCC = 22050, 1024, 512, 64, 30
FULL = ["mean", "std", "min", "max", "p10", "p50", "p90", "skew", "kurt"]; RED = ["mean", "std", "p10", "p90"]

def stats(M, names, prefix, out):
    M = np.atleast_2d(M)
    f = {"mean": M.mean(1), "std": M.std(1), "min": M.min(1), "max": M.max(1), "p10": np.percentile(M, 10, 1),
         "p50": np.percentile(M, 50, 1), "p90": np.percentile(M, 90, 1)}
    if "skew" in names:
        f["skew"] = np.nan_to_num(skew(M, axis=1)) if M.shape[1] > 2 else np.zeros(len(M))
        f["kurt"] = np.nan_to_num(kurtosis(M, axis=1)) if M.shape[1] > 3 else np.zeros(len(M))
    for s in names:
        for i, v in enumerate(f[s]): out[f"{prefix}_{i}_{s}"] = float(v)

def delta(M, order=1):
    try: return librosa.feature.delta(M, order=order)
    except Exception: return np.zeros_like(M)

def extract(path, pad):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    f = {"meta_sr": sr, "meta_dur": len(y) / sr}
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    pk = float(np.abs(y).max()); f["meta_peak"] = pk; f["meta_rms_db"] = float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9))
    if pk > 0: y = y / pk
    yt, _ = librosa.effects.trim(y, top_db=40, frame_length=NFFT, hop_length=HOP)
    if len(yt) >= NFFT: y = yt
    f["meta_trim_dur"] = len(y) / SR
    if pad == "repeat" and len(y) < SR: y = np.tile(y, int(np.ceil(SR / len(y))))[:SR]
    if len(y) < NFFT: y = np.pad(y, (0, NFFT - len(y)))
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP)) ** 2
    mel = librosa.feature.melspectrogram(S=S, sr=SR, n_mels=NMEL); L = librosa.power_to_db(mel, ref=np.max, top_db=80)
    mf = librosa.feature.mfcc(S=L, n_mfcc=NMFCC); d1, d2 = delta(mf), delta(mf, 2)
    rms = librosa.feature.rms(S=np.sqrt(S), frame_length=NFFT, hop_length=HOP)
    spec = np.vstack([librosa.feature.spectral_centroid(S=np.sqrt(S), sr=SR), librosa.feature.spectral_bandwidth(S=np.sqrt(S), sr=SR),
                      librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=SR, roll_percent=.85), librosa.feature.spectral_flatness(S=np.sqrt(S)),
                      librosa.feature.zero_crossing_rate(y, frame_length=NFFT, hop_length=HOP)[:, :S.shape[1]], rms[:, :S.shape[1]]])
    con = librosa.feature.spectral_contrast(S=np.sqrt(S), sr=SR); chroma = librosa.feature.chroma_stft(S=S, sr=SR)
    oenv = librosa.onset.onset_strength(S=L, sr=SR)
    stats(mf, FULL, "mfcc", f); stats(d1, FULL, "dmfcc", f); stats(spec, FULL, "spec", f); stats(con, FULL, "contrast", f)
    stats(oenv[None], FULL, "onset", f); stats(L, RED, "logmel", f); stats(d2, RED, "ddmfcc", f); stats(chroma, RED, "chroma", f)
    r = rms[0]; f["meta_silence_ratio"] = float((r < .01 * r.max()).mean()) if r.max() > 0 else 1.0
    on = librosa.onset.onset_detect(onset_envelope=oenv, sr=SR, hop_length=HOP); f["meta_onset_rate"] = len(on) / max(f["meta_trim_dur"], .05)
    o = oenv - oenv.mean()
    if len(o) > 4 and o.std() > 0:
        ac = np.correlate(o, o, "full")[len(o) - 1:]; ac /= ac[0]; f["meta_onset_acpeak"] = float(ac[1:len(o) // 2 + 1].max()) if len(o) > 3 else 0.
    else: f["meta_onset_acpeak"] = 0.
    # ---- X_MOD (fix #1): modulation spectrum of 16 band envelopes + temporal envelope
    T = L.shape[1]; B = L.reshape(16, 4, T).mean(1); fr = SR / HOP
    if T >= 8:
        Mf = np.abs(np.fft.rfft(B - B.mean(1, keepdims=True), axis=1)); mfreq = np.fft.rfftfreq(T, 1 / fr)
        for k, (lo, hi) in enumerate([(.5, 1), (1, 2), (2, 4), (4, 8), (8, 16)]):
            sel = (mfreq >= lo) & (mfreq < hi); v = Mf[:, sel].mean(1) / np.sqrt(T) if sel.any() else np.zeros(16)
            for b in range(16): f[f"X_MOD_mod{k}_b{b}"] = float(v[b])
    else:
        for k in range(5):
            for b in range(16): f[f"X_MOD_mod{k}_b{b}"] = 0.
    e = L.max(0); am = int(e.argmax())
    f["X_MOD_attack"] = am / max(T - 1, 1); f["X_MOD_decay_slope"] = float(np.polyfit(np.arange(T - am), e[am:], 1)[0]) if T - am > 2 else 0.
    for p in (10, 50, 90): f[f"X_MOD_env_p{p}"] = float(np.percentile(e, p))
    f["X_MOD_frac_near_max"] = float((e > e.max() - 10).mean())
    dB = np.abs(np.diff(B, axis=1)).mean(1) if T > 1 else np.zeros(16)
    for b in range(16): f[f"X_MOD_dlogmel_b{b}"] = float(dB[b])
    # ---- X_BW (fix #9): recording bandwidth / quality
    ps = S.mean(1) + 1e-12; fq = librosa.fft_frequencies(sr=SR, n_fft=NFFT); db = 10 * np.log10(ps / ps.max())
    f["X_BW_eff_bw"] = float(fq[np.where(db > -50)[0].max()]); f["X_BW_hf_frac"] = float(ps[fq > 6000].sum() / ps.sum())
    f["X_BW_lf_frac"] = float(ps[fq < 150].sum() / ps.sum())
    r99 = librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=SR, roll_percent=.99)[0]; f["X_BW_roll99_mean"] = float(r99.mean()); f["X_BW_roll99_p90"] = float(np.percentile(r99, 90))
    frames = np.vstack([mf, d1]).T.astype(np.float16)
    return f, frames

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="train"); ap.add_argument("--pad", default="zero"); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    ids = list(pd.read_csv(os.path.join(ROOT, "data", f"{a.split}.csv")).id)
    adir = os.path.join(ROOT, "data", "audio", "audio", a.split); out = os.path.join(ROOT, "work", "clean"); os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=a.jobs, batch_size=8, verbose=0)(delayed(extract)(os.path.join(adir, i + ".wav"), a.pad) for i in ids)
    df = pd.DataFrame([r[0] for r in res], index=pd.Index(ids, name="id"))
    assert np.isfinite(df.values).all(), "non-finite features"
    df.to_pickle(os.path.join(out, f"{a.split}_{a.pad}_stats.pkl"))
    np.savez_compressed(os.path.join(out, f"{a.split}_{a.pad}_frames.npz"), **{i: r[1] for i, r in zip(ids, res)})
    print(f"{a.split}/{a.pad}: {df.shape[0]} clips x {df.shape[1]} features "
          f"(friend {sum(not c.startswith('X_') for c in df.columns)}, X_MOD {sum(c.startswith('X_MOD') for c in df.columns)}, X_BW {sum(c.startswith('X_BW') for c in df.columns)})")
