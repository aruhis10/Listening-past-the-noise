"""Error analysis on the sandbox (train only): where does the v05 blend fail, and which raw-audio
properties explain the failures? Writes arena/diag/{clip_props.csv, report.txt, listen_*.csv}."""
import os, sys, numpy as np, pandas as pd, soundfile as sf, librosa
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox")); import kit

def props(cid):
    y, sr = sf.read(os.path.join(kit.AUDIO_DIR, cid + ".wav"), dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2 + 1e-12
    fr = np.fft.rfftfreq(2048, 1 / sr); spec = S.mean(1); db = 10 * np.log10(spec / spec.max())
    rms = np.sqrt(S.sum(0)); rdb = 20 * np.log10(rms / rms.max() + 1e-9)
    act = rdb > -40
    on = librosa.onset.onset_detect(y=y, sr=sr, hop_length=512, units="time")
    return dict(id=cid, dur=len(y) / sr, active_frac=act.mean(), active_s=act.sum() * 512 / sr,
                rms_dbfs=20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9), peak=np.abs(y).max(),
                clip_frac=(np.abs(y) > 0.99).mean(), dc=float(y.mean()), zero_frac=(y == 0).mean(),
                bw_hz=fr[np.where(db > -50)[0].max()],  # effective bandwidth: low => resampled/low-pass
                lowfreq_frac=spec[fr < 150].sum() / spec.sum(), hf_frac=spec[fr > 6000].sum() / spec.sum(),
                centroid=(fr * spec).sum() / spec.sum(), onsets_ps=len(on) / max(len(y) / sr, .1),
                rms_std_db=rdb[act].std() if act.sum() > 1 else 0, flatness=float(librosa.feature.spectral_flatness(S=np.sqrt(S)).mean()))

tr = kit.load_train()
P = pd.read_csv(os.path.join(ROOT, "arena", "diag", "clip_props.csv")) if os.path.exists(os.path.join(HERE, "clip_props.csv")) else \
    pd.DataFrame(Parallel(n_jobs=8, batch_size=32)(delayed(props)(c) for c in tr.id))
P.to_csv(os.path.join(HERE, "clip_props.csv"), index=False)
d = tr.merge(P, on="id")

ids = pd.read_csv(os.path.join(ROOT, "arena", "oof", "ids.csv"))
L = lambda n: np.log(np.clip(np.load(os.path.join(ROOT, "arena", "oof", n + ".npy")), 1e-6, 1))
Pr = np.exp(.33 * L("B") + .11 * L("A") + .56 * L("F_trim")); Pr /= Pr.sum(1, keepdims=True)
y = ids.label.map(kit.CIDX).values; t3 = kit.top3(Pr)
ids["ap"] = sum((t3[:, k] == y) / (k + 1) for k in range(3)); ids["pred"] = [kit.CLASSES[j] for j in t3[:, 0]]
ids["p_true"] = Pr[np.arange(len(y)), y]
v = ids.merge(P, on="id")
out = []; w = out.append
w(f"verified OOF clips: {len(v)}  MAP@3 (v05 blend) {v.ap.mean():.4f}  top1 {(v.pred==v.label).mean():.3f}\n")
w("=== MAP@3 by quartile of each audio property (verified OOF) ===")
for c in ["dur", "active_s", "active_frac", "rms_dbfs", "bw_hz", "lowfreq_frac", "hf_frac", "centroid", "onsets_ps", "rms_std_db", "flatness", "zero_frac"]:
    q = pd.qcut(v[c].rank(method="first"), 4, labels=False)
    g = v.groupby(q).agg(lo=(c, "min"), hi=(c, "max"), ap=("ap", "mean"), n=("ap", "size"))
    w(f"{c:13s} " + "  ".join(f"[{r.lo:.3g}-{r.hi:.3g}] {r.ap:.3f}" for r in g.itertuples()))
w("\n=== per-class (verified OOF): n, MAP@3, median dur, active_s, bw ===")
pc = v.groupby("label").agg(n=("ap", "size"), ap=("ap", "mean"), dur=("dur", "median"), act=("active_s", "median"), bw=("bw_hz", "median")).sort_values("ap")
w(pc.round(3).to_string())
w("\n=== top confusions (true -> predicted top1, verified OOF) ===")
cf = v[v.pred != v.label].groupby(["label", "pred"]).size().sort_values(ascending=False).head(20)
w(cf.to_string())
w("\n=== verified vs unverified shift (median) ===")
w(d.groupby("checked")[["dur", "active_s", "active_frac", "rms_dbfs", "bw_hz", "clip_frac", "zero_frac", "onsets_ps"]].median().round(3).to_string())
w(f"\nbandwidth < 8 kHz (likely upsampled/low-passed): {(d.bw_hz<8000).mean():.3f} of all train; MAP@3 on those verified {v[v.bw_hz<8000].ap.mean():.3f} (n={(v.bw_hz<8000).sum()})")
w(f"clipping >0.1% samples: {(d.clip_frac>1e-3).mean():.3f};  >50% digital zeros: {(d.zero_frac>.5).mean():.3f};  active_s<0.3: {(d.active_s<.3).mean():.3f}")
open(os.path.join(HERE, "report.txt"), "w").write("\n".join(out)); print("\n".join(out))

# listening lists: confused pairs (wrong verified clips + a correct reference of each class), and odd recordings
rows = []
for (a, b), _ in cf.head(10).items():
    for r in v[(v.label == a) & (v.pred == b)].head(3).itertuples(): rows.append((a, b, "WRONG", r.id, round(r.dur, 2)))
    for cls in (a, b):
        r = v[(v.label == cls) & (v.pred == cls)].sort_values("p_true", ascending=False).head(1)
        for x in r.itertuples(): rows.append((a, b, f"REF {cls}", x.id, round(x.dur, 2)))
pd.DataFrame(rows, columns=["true", "pred", "role", "id", "dur"]).assign(path=lambda x: "arena/sandbox/audio/" + x.id + ".wav").to_csv(os.path.join(HERE, "listen_confusions.csv"), index=False)
odd = v.sort_values("ap").head(25)[["id", "label", "pred", "ap", "dur", "active_s", "bw_hz", "rms_dbfs"]]
odd.assign(path="arena/sandbox/audio/" + odd.id + ".wav").to_csv(os.path.join(HERE, "listen_worst.csv"), index=False)
