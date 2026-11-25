"""Acoustic profile of each class in the top confused pairs (verified sandbox clips only), to guide listening."""
import os, sys, numpy as np, pandas as pd, soundfile as sf, librosa
from joblib import Parallel, delayed
sys.path.insert(0, "arena/sandbox"); import kit
PAIRS = [("C03","C27"),("C38","C25"),("C05","C26"),("C26","C11"),("C08","C16"),("C03","C09"),("C03","C18"),("C02","C38"),("C09","C01"),("C36","C10"),("C38","C23"),("C37","C17"),("C39","C34")]
CL = sorted({c for p in PAIRS for c in p})
def prof(cid):
    y, sr = sf.read(f"{kit.AUDIO_DIR}/{cid}.wav", dtype="float32"); y = y[: sr * 8]
    yt, _ = librosa.effects.trim(y, top_db=40); y = yt if len(yt) > 2048 else y
    H, Pc = librosa.effects.hpss(y); harm = (H**2).sum() / ((H**2).sum() + (Pc**2).sum() + 1e-12)
    f0, vf, _ = librosa.pyin(y, fmin=50, fmax=2000, sr=sr, frame_length=2048)
    env = np.abs(librosa.feature.rms(y=y)[0]); pk = env.argmax()
    return dict(id=cid, harm=harm, voiced=np.mean(vf), f0=np.nanmedian(f0) if np.any(vf) else np.nan,
                attack_ms=pk * 512 / sr * 1000, decays=float(env[-1] / (env.max() + 1e-9)))
tr = kit.load_train(); v = tr[(tr.checked == 1) & tr.label.isin(CL)]
X = pd.DataFrame(Parallel(n_jobs=8)(delayed(prof)(c) for c in v.id)).merge(v, on="id").merge(pd.read_csv("arena/diag/clip_props.csv"), on="id")
g = X.groupby("label").agg(n=("id","size"), dur=("dur","median"), active=("active_frac","median"), onsets=("onsets_ps","median"),
    centroid=("centroid","median"), bw_khz=("bw_hz", lambda s: s.median()/1000), lowf=("lowfreq_frac","median"), flat=("flatness","median"),
    harm=("harm","median"), voiced=("voiced","median"), f0=("f0","median"), attack_ms=("attack_ms","median"), end_level=("decays","median"))
g.round(3).to_csv("arena/diag/class_profiles.csv"); print(g.round(2).to_string())
