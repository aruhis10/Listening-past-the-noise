"""Deep-ish EDA on the TRAIN SANDBOX (holdout and test excluded). Writes EDA.md + eda/figs/*.png."""
import os, sys, hashlib, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox"))
import kit  # noqa

FIG = os.path.join(ROOT, "eda", "figs"); os.makedirs(FIG, exist_ok=True)
out = []
P = out.append

df = kit.load_train()
cf = kit.load_clip_features()
d = df.merge(cf, on="id")
feat_cols = [c for c in cf.columns if c not in ("id",)]
X = d[feat_cols].values.astype(np.float64)
X = np.nan_to_num(X)
y = d.label.map(kit.CIDX).values
ver = d.checked.values == 1

P("# EDA — train sandbox (5,418 clips; secret holdout and test set excluded)\n")
# ---------- labels
cnt = d.groupby("label").agg(total=("id", "size"), verified=("checked", "sum"))
cnt["unverified"] = cnt.total - cnt.verified
P("## 1. Labels\n")
P(f"- {len(d)} clips, {ver.sum()} verified ({ver.mean():.1%}), {len(cnt)} classes.")
P(f"- Clips/class: min {cnt.total.min()} ({cnt.total.idxmin()}), median {int(cnt.total.median())}, max {cnt.total.max()} ({cnt.total.idxmax()}). Imbalance ratio {cnt.total.max()/cnt.total.min():.1f}x.")
P(f"- Verified/class: {dict(cnt.verified.value_counts())} (value: #classes). Classes with many verified: {list(cnt[cnt.verified > 20].index)} — these are small classes that are almost fully verified.")
fig, ax = plt.subplots(figsize=(14, 4))
cnt[["verified", "unverified"]].plot.bar(stacked=True, ax=ax); ax.set_title("Clips per class"); fig.tight_layout(); fig.savefig(f"{FIG}/class_counts.png", dpi=90); plt.close()

# ---------- audio properties
P("\n## 2. Audio properties\n")
dur = d.duration
P(f"- Duration: min {dur.min():.2f}s, median {dur.median():.2f}s, mean {dur.mean():.2f}s, max {dur.max():.2f}s. <1s: {(dur<1).mean():.1%}, >10s: {(dur>10).mean():.1%}, >=29.9s: {(dur>=29.9).mean():.1%}.")
dc = d.groupby("label").duration.median().sort_values()
P(f"- Median duration per class ranges from {dc.iloc[0]:.1f}s ({dc.index[0]}) to {dc.iloc[-1]:.1f}s ({dc.index[-1]}) -> duration is itself a discriminative feature.")
P(f"- Verified vs unverified median duration: {d[ver].duration.median():.2f}s vs {d[~ver].duration.median():.2f}s.")
P(f"- Clipping: {(d.clip_frac>0.001).mean():.1%} of clips have >0.1% samples at |x|>0.99. Peak amplitude median {d.peak.median():.2f}, {(d.peak<0.05).mean():.1%} very quiet clips (peak<0.05) -> per-clip loudness normalisation matters.")
fig, ax = plt.subplots(figsize=(14, 4))
d.boxplot("duration", by="label", ax=ax, rot=90); ax.set_yscale("log"); plt.suptitle(""); ax.set_title("Duration by class (log)"); fig.tight_layout(); fig.savefig(f"{FIG}/duration_by_class.png", dpi=90); plt.close()

# ---------- duplicates
P("\n## 3. Duplicates\n")
h = {}
for i in d.id:
    with open(os.path.join(kit.AUDIO_DIR, i + ".wav"), "rb") as f:
        h[i] = hashlib.md5(f.read()[44:]).hexdigest()
d["md5"] = d.id.map(h)
dup = d[d.duplicated("md5", keep=False)]
P(f"- Exact audio duplicates: {dup.md5.nunique()} groups, {len(dup)} clips.")
if len(dup):
    conf = dup.groupby("md5").label.nunique()
    P(f"  - groups with conflicting labels: {(conf>1).sum()}")
Z = StandardScaler().fit_transform(X)
Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
near = 0; near_conf = 0
for s in range(0, len(Zn), 1000):
    S = Zn[s:s+1000] @ Zn.T
    for r in range(S.shape[0]):
        S[r, s + r] = -1
    ii, jj = np.where(S > 0.995)
    near += len(ii); near_conf += int((y[s + ii] != y[jj]).sum())
P(f"- Near-duplicate pairs (cosine>0.995 on standardised features): {near//2}, of which {near_conf//2} have different labels.")

# ---------- feature space
P("\n## 4. Feature space\n")
pca = PCA(50, random_state=0).fit(Z)
P(f"- {Z.shape[1]} clip-level features; PCA: 10 comps explain {pca.explained_variance_ratio_[:10].sum():.1%}, 50 explain {pca.explained_variance_ratio_.sum():.1%}.")
Zp = pca.transform(Z)
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
axs[0].scatter(Zp[~ver, 0], Zp[~ver, 1], s=3, c="lightgray", label="unverified")
sc = axs[0].scatter(Zp[ver, 0], Zp[ver, 1], s=8, c=y[ver], cmap="tab20"); axs[0].set_title("PCA (verified coloured by class)")
axs[1].scatter(Zp[:, 0], Zp[:, 1], s=3, c=ver, cmap="coolwarm"); axs[1].set_title("PCA coloured by checked")
fig.tight_layout(); fig.savefig(f"{FIG}/pca.png", dpi=90); plt.close()

# ---------- baselines + noise estimate
P("\n## 5. Baselines and label-noise estimate\n")
def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
skf = StratifiedKFold(5, shuffle=True, random_state=0)
vidx = np.where(ver)[0]; uidx = np.where(~ver)[0]
res = {"ver_only": [], "all_equal": [], "all_w": []}
oof_ver = np.zeros((len(vidx), 41))
for tr, te in skf.split(vidx, y[vidx]):
    te_i = vidx[te]; tr_v = vidx[tr]
    m = lr().fit(X[tr_v], y[tr_v]); p = m.predict_proba(X[te_i]); oof_ver[te] = p
    res["ver_only"].append(kit.map3(d.label.values[te_i], p))
    tr_all = np.concatenate([tr_v, uidx])
    m = lr().fit(X[tr_all], y[tr_all]); res["all_equal"].append(kit.map3(d.label.values[te_i], m.predict_proba(X[te_i])))
    w = np.where(ver[tr_all], 1.0, 0.3)
    m = lr(); m.fit(X[tr_all], y[tr_all], logisticregression__sample_weight=w)
    res["all_w"].append(kit.map3(d.label.values[te_i], m.predict_proba(X[te_i])))
for k, v in res.items():
    P(f"- LogReg on clip stats, 5-fold CV MAP@3 on verified rows — **{k}**: {np.mean(v):.4f} ± {np.std(v):.4f}")
acc_ver = (oof_ver.argmax(1) == y[vidx]).mean()

# noise: model trained on ALL verified, applied to unverified
mv = lr().fit(X[vidx], y[vidx]); pu = mv.predict_proba(X[uidx])
agree1 = (pu.argmax(1) == y[uidx]).mean()
agree3 = np.mean([y[uidx][i] in np.argsort(-pu[i])[:3] for i in range(len(uidx))])
est_noise = 1 - agree1 / acc_ver
P(f"- Verified-only model: OOF top-1 acc on verified = {acc_ver:.3f}. On unverified rows it agrees with the given label {agree1:.3f} (top-1) / {agree3:.3f} (top-3).")
P(f"- **Rough noise-rate estimate** = 1 - agree/acc ≈ **{est_noise:.0%}** of unverified labels are wrong (assumes errors are class-independent; treat as ballpark).")
# cross-val on all-data model to get out-of-fold probs for unverified -> confident-learning style
oof_all = np.zeros((len(d), 41))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=1).split(X, y):
    w = np.where(ver[tr], 1.0, 0.3)
    m = lr(); m.fit(X[tr], y[tr], logisticregression__sample_weight=w); oof_all[te] = m.predict_proba(X[te])
pc = oof_all[uidx]; given = y[uidx]
thr = np.array([oof_all[y == c, c].mean() for c in range(41)])
conf_pred = pc.argmax(1)
p_given = pc[np.arange(len(uidx)), given]
suspect = (conf_pred != given) & (pc.max(1) > 0.5) & (p_given < 0.05)
P(f"- Confident-learning style: {suspect.mean():.1%} of unverified clips are *confidently* mislabelled (OOF prob of given label <0.05 while another class >0.5).")
per = pd.DataFrame({"label": d.label.values[uidx], "agree": pu.argmax(1) == given}).groupby("label").agree.mean().sort_values()
P(f"- Per-class agreement (verified-model vs given label) — lowest: {', '.join(f'{k} {v:.2f}' for k,v in per.head(6).items())}; highest: {', '.join(f'{k} {v:.2f}' for k,v in per.tail(5).items())}.")
pairs = pd.Series(list(zip(d.label.values[uidx][suspect], np.array(kit.CLASSES)[conf_pred[suspect]]))).value_counts()
P(f"- Top (given -> model-predicted) pairs among suspects: {', '.join(f'{a}->{b} ({n})' for (a,b),n in pairs.head(10).items())}.")
spread = pairs.groupby(level=0).size() if len(pairs) else None
ent = pd.Series(conf_pred[suspect]).value_counts(normalize=True)
P(f"- Suspects' predicted classes spread over {ent.size} classes (max share {ent.max():.1%}) -> noise looks {'fairly uniform / random' if ent.max() < 0.08 else 'concentrated in a few target classes'}.")
pd.DataFrame({"id": d.id.values[uidx], "given": d.label.values[uidx], "pred": np.array(kit.CLASSES)[conf_pred], "p_given": p_given, "p_max": pc.max(1)}).to_csv(os.path.join(ROOT, "eda", "unverified_oof.csv"), index=False)

# duration vs agreement
bins = pd.cut(d.duration.values[uidx], [0, 1, 2, 4, 8, 16, 40])
P(f"- Agreement by duration bin: {', '.join(f'{b}: {v:.2f}' for b,v in pd.Series(pu.argmax(1)==given).groupby(bins, observed=True).mean().items())}.")

P("\n## 6. Takeaways for modelling\n")
P("""- Validation must use **verified rows only**; unverified labels can't be trusted as ground truth.
- Noisy rows still carry signal — compare `ver_only` vs `all_equal` vs `all_w` above to see whether they help and how much down-weighting matters.
- Strong class imbalance + very different durations -> consider class weights / duration-aware features, and frame/segment-level modelling for long clips.
- A large fraction of unverified labels look wrong -> label cleaning (filter/relabel/EM over true label/self-training) is a key lever.
- Some classes are almost fully verified (small classes) — these are reliable anchors.""")
P("\nFigures: `eda/figs/class_counts.png`, `eda/figs/duration_by_class.png`, `eda/figs/pca.png`. OOF table: `eda/unverified_oof.csv`.")

open(os.path.join(ROOT, "EDA.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
