"""Validated blend of medhansh's final_top5 (5-member equal average of label-propagation models) with the
main-branch v09 graph. Both have OOF probabilities on the SAME 5 folds of the 620 checked clips
(StratifiedKFold(5, shuffle, 42)). Blend: geometric  log P = (1-w) log P_top5 + w log P_graph  or linear.
Weight chosen on uniform (class-balanced) MAP@3 OOF; honesty check = nested CV over the 5 folds.
Usage: python src/fit_blend_top5_graph.py MED_DIR GRAPH_OOF.npy GRAPH_TEST_PROBA.npy OUT_PREFIX"""
import os, sys, joblib, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
med, goof_p, gtst_p, outp = sys.argv[1:5]
sys.path.insert(0, med); from p4.priors import sinkhorn_balance  # noqa
MEMBERS = ["multiview_noisy:ldaprop2.v4", "multiview_noisy:ldaprop2.v4a7", "multiview_sweep:ldaprop2.v4k35",
           "multiview_sweep:ldaprop2.fvsplit", "multiview_classrel:ldaprop2.v4"]
arts = {t: joblib.load(os.path.join(med, "artifacts", t + ".joblib")) for t in {m.split(":")[0] for m in MEMBERS}}
ref = arts["multiview_noisy"]; y = ref["y_checked"]; classes = list(ref["classes"]); test_ids = ref["test_ids"]
assert classes == [f"C{i:02d}" for i in range(1, 42)]
nz = lambda p: np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(1, keepdims=True)
T_oof = nz(sum(arts[t]["oof"][m] for t, m in (k.split(":") for k in MEMBERS)) / 5)
T_tst = nz(sum(arts[t]["tst"][m] for t, m in (k.split(":") for k in MEMBERS)) / 5)
G_oof, G_tst = nz(np.load(goof_p)), nz(np.load(gtst_p))
# graph OOF rows are checked clips in train.csv order; medhansh's y_checked must be in that same order
tr = pd.read_csv(os.path.join(med, "..", "data", "train.csv")); yc_tr = tr[tr.checked == 1].label.map(classes.index).values
assert np.array_equal(yc_tr, y), "checked-row order differs"
w_cls = 1 / np.bincount(y, minlength=41)[y]
def map3(p, idx=None, uniform=True):
    idx = np.arange(len(y)) if idx is None else idx; yy = y[idx]
    r = (p[idx] > p[idx, yy][:, None]).sum(1); ap = np.where(r < 3, 1 / (r + 1), 0); ww = w_cls[idx] if uniform else np.ones(len(idx))
    return (ap * ww).sum() / ww.sum()
def blend(A, B, w, mode): return nz(np.exp((1 - w) * np.log(A) + w * np.log(B))) if mode == "geo" else nz((1 - w) * A + w * B)
W = np.round(np.arange(0, 0.71, 0.05), 2)
print(f"top5 alone  OOF uniform {map3(T_oof):.4f} plain {map3(T_oof, uniform=False):.4f}")
print(f"graph alone OOF uniform {map3(G_oof):.4f} plain {map3(G_oof, uniform=False):.4f}")
best = {}
for mode in ["geo", "lin"]:
    sc = [map3(blend(T_oof, G_oof, w, mode)) for w in W]
    print(mode, " ".join(f"{w:.2f}:{s:.4f}" for w, s in zip(W, sc))); best[mode] = (max(sc), W[int(np.argmax(sc))])
# nested: pick (mode, w) on 4 folds, score on the 5th
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)); nest, base, picks = [], [], []
for trn, val in folds:
    cand = [(map3(blend(T_oof, G_oof, w, m), trn), m, w) for m in ["geo", "lin"] for w in W]
    _, m, w = max(cand); picks.append((m, w)); nest.append(map3(blend(T_oof, G_oof, w, m), val)); base.append(map3(T_oof, val))
d = np.array(nest) - np.array(base)
print(f"NESTED uniform: blend {np.mean(nest):.4f} vs top5 {np.mean(base):.4f}  gain {d.mean():+.4f} (per fold {np.round(d, 4)}) picks {picks}")
# paired bootstrap of the chosen full-data blend vs top5 (uniform weights)
mode, w = max((best[m][0], m) for m in best)[1], None; w = best[mode][1]
Pb = blend(T_oof, G_oof, w, mode); rng = np.random.default_rng(0); g = []
def ap_vec(p): r = (p > p[np.arange(len(y)), y][:, None]).sum(1); return np.where(r < 3, 1 / (r + 1), 0)
a1, a0 = ap_vec(Pb), ap_vec(T_oof)
for _ in range(2000):
    i = rng.integers(0, len(y), len(y)); g.append(((a1[i] - a0[i]) * w_cls[i]).sum() / w_cls[i].sum())
print(f"chosen {mode} w={w}: bootstrap gain {np.mean(g):+.4f}  95% CI [{np.percentile(g, 2.5):+.4f}, {np.percentile(g, 97.5):+.4f}]  P(gain>0) {np.mean(np.array(g) > 0):.2f}")
# test: reproduce final_top5 CSV as a sanity check, then write the blend
def write(p, path):
    top = np.argsort(-p, 1)[:, :3]; pd.DataFrame({"id": test_ids, "label": [" ".join(classes[j] for j in r) for r in top]}).to_csv(path, index=False); return top
ss = pd.read_csv(os.path.join(med, "..", "data", "sample_submission.csv")); assert np.array_equal(ss.id.values, test_ids)
fin = pd.read_csv(os.path.join(med, "final", "final_top5_uniform_bal0.5.csv")).label.str.split().str[0].map(classes.index).values
rec = sinkhorn_balance(T_tst, strength=0.5).argmax(1); print(f"reconstructed final_top5 top-1 agreement with the submitted CSV: {np.mean(rec == fin):.3f}")
P = sinkhorn_balance(blend(T_tst, G_tst, w, mode), strength=0.5)
top = write(P, f"{outp}_{mode}{w:g}_bal0.5.csv")
print(f"wrote {outp}_{mode}{w:g}_bal0.5.csv: top-1 changed vs submitted final_top5 {np.mean(top[:, 0] != fin):.3f}")
np.save(f"{outp}_{mode}{w:g}_proba.npy", P)
