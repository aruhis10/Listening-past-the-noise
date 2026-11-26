"""Pair specialists on top of the pk04 member blend: for the most-confused class pairs, a binary LogReg (F + C features,
checked clips + low-weight unchecked clips of the two classes) re-splits the pair's probability mass on clips whose top-2
is exactly that pair:  p_a' = (p_a + p_b) * ((1 - lam) * p_a / (p_a + p_b) + lam * q_a).
Honest evaluation: outer 5 folds = run.py folds. Inside each outer fold the pairs, the number of pairs P and lam are
chosen by inner 4-fold CV on the training folds only; the held-out fold is scored once.
Usage: python src/pair_specialists.py MED_DIR OUT.csv"""
import os, sys, joblib, numpy as np, pandas as pd
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena", "graph")); import lp  # noqa  (standardised F and C views, labels)
med, out = sys.argv[1], sys.argv[2]; sys.path.insert(0, med); from p4.priors import sinkhorn_balance  # noqa
CL = [f"C{i:02d}" for i in range(1, 42)]
nz = lambda p: np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(1, keepdims=True)
# ---- pk04 base blend (full-data greedy weights from src/fit_blend_members.py)
BASE = os.environ.get("BASE_BLEND", "")   # prefix written by fit_blend_members.py (<out> without .csv); "" = pk04
arts = {"multiview_noisy": joblib.load(os.path.join(med, "artifacts", "multiview_noisy.joblib"))}
if BASE:
    BO, BT = np.load(BASE + "_oof.npy"), nz(np.load(BASE + "_tst.npy"))
else:
    W = {"multiview_noisy:ldaprop2.v4": 1 / 6, "multiview_sweep:ldaprop2.fvsplit": 1 / 3, "multiview_classrel:ldaprop2.v4": 1 / 6}
    arts.update({t: joblib.load(os.path.join(med, "artifacts", t + ".joblib")) for t in {k.split(":")[0] for k in W}})
    BO = sum(w * nz(arts[k.split(":")[0]]["oof"][k.split(":")[1]]) for k, w in W.items()) + nz(np.load(os.path.join(ROOT, "arena/graph/oof620_v09.npy"))) / 3
    BT = sum(w * nz(arts[k.split(":")[0]]["tst"][k.split(":")[1]]) for k, w in W.items()) + nz(np.load(os.path.join(ROOT, "submissions/sub_v10_graph3view_rebuild_proba.npy"))) / 3
y = arts["multiview_noisy"]["y_checked"]; ids = arts["multiview_noisy"]["test_ids"]
X = np.hstack([lp.XS, lp.XS2]); cpos = np.flatnonzero(lp.CHK); assert np.array_equal(lp.YALL[cpos], y)
upos = np.flatnonzero((~lp.CHK) & (lp.YALL >= 0)); Xte = X[lp.NTR:]
wc = 1 / np.bincount(y, minlength=41)[y]
def ap(p, yy): r = (p > p[np.arange(len(yy)), yy][:, None]).sum(1); return np.where(r < 3, 1 / (r + 1), 0)
def uni(p, idx): return (ap(p[idx], y[idx]) * wc[idx]).sum() / wc[idx].sum()
def pairs_from(idx, P):
    t1 = BO[idx].argmax(1); c = Counter(tuple(sorted((a, b))) for a, b in zip(y[idx], t1) if a != b)
    return [p for p, n in c.most_common(P) if n >= 2]
def fit_spec(a, b, train_c):
    """binary LogReg a-vs-b: checked clips (positions into cpos) of a/b + unchecked clips labelled a/b at weight 0.1"""
    tc = train_c[np.isin(y[train_c], [a, b])]; tu = upos[np.isin(lp.YALL[upos], [a, b])]
    Xs = np.vstack([X[cpos[tc]], X[tu]]); ys = np.r_[y[tc] == a, lp.YALL[tu] == a].astype(int)
    if len(set(ys)) < 2: return None
    sw = np.r_[np.ones(len(tc)), np.full(len(tu), 0.1)]
    return LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced").fit(Xs, ys, sample_weight=sw)
def apply(P0, Xq, specs, lam):
    P = P0.copy(); top2 = np.argsort(-P, 1)[:, :2]
    for (a, b), m in specs.items():
        if m is None: continue
        sel = np.flatnonzero(((top2[:, 0] == a) & (top2[:, 1] == b)) | ((top2[:, 0] == b) & (top2[:, 1] == a)))
        if not len(sel): continue
        qa = m.predict_proba(Xq[sel])[:, 1]; s = P[sel, a] + P[sel, b]; fa = P[sel, a] / s
        na = (1 - lam) * fa + lam * qa; P[sel, a], P[sel, b] = s * na, s * (1 - na)
    return P
GRID_P, GRID_L = [3, 6, 10, 15], [0.25, 0.5, 0.75, 1.0]
def choose(train_c):
    """inner 4-fold CV on train_c: specialists fit on inner-train, applied to inner-val; pick (P, lam) maximising uniform MAP@3"""
    sc = {(P, l): [] for P in GRID_P for l in GRID_L}; base = []
    for itr, iva in StratifiedKFold(4, shuffle=True, random_state=7).split(train_c, y[train_c]):
        tr_i, va_i = train_c[itr], train_c[iva]; pr = pairs_from(tr_i, max(GRID_P)); base.append(uni(BO, va_i))
        specs_all = {p: fit_spec(*p, tr_i) for p in pr}
        for P in GRID_P:
            specs = {p: specs_all[p] for p in pr[:P]}
            for l in GRID_L:
                Pq = BO.copy(); Pq[va_i] = apply(BO[va_i], X[cpos[va_i]], specs, l); sc[(P, l)].append(uni(Pq, va_i))
    best = max(sc, key=lambda k: np.mean(sc[k])); return best, np.mean(sc[best]) - np.mean(base)
outer, base_s, picks = [], [], []
for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(y, y):
    (P, l), inner_gain = choose(tr)
    if inner_gain <= 0: P, l = 0, 0.0                       # inner CV says: don't use specialists
    specs = {p: fit_spec(*p, tr) for p in pairs_from(tr, P)} if P else {}
    Pq = BO.copy(); Pq[va] = apply(BO[va], X[cpos[va]], specs, l)
    outer.append(uni(Pq, va)); base_s.append(uni(BO, va)); picks.append((P, l, list(specs)[:3]))
    print(f"fold: P={P} lam={l} inner gain {inner_gain:+.4f} | outer {outer[-1]:.4f} vs base {base_s[-1]:.4f}", flush=True)
d = np.array(outer) - np.array(base_s)
print(f"NESTED uniform: pk04+specialists {np.mean(outer):.4f} vs pk04 {np.mean(base_s):.4f}  gain {d.mean():+.4f}  per fold {np.round(d, 4)}")
allc = np.arange(len(y)); (P, l), g = choose(allc); print(f"full-data choice: P={P} lam={l} (inner gain {g:+.4f}) pairs {[(CL[a], CL[b]) for a, b in pairs_from(allc, P)]}")
specs = {p: fit_spec(*p, allc) for p in pairs_from(allc, P)} if g > 0 else {}
PT = sinkhorn_balance(apply(nz(BT), Xte, specs, l if g > 0 else 0.0), strength=0.5)
sub = pd.read_csv(os.path.join(med, "final", "final_top5_uniform_bal0.5.csv")).set_index("id").label.loc[ids]; R = np.zeros_like(PT)
for i, lab in enumerate(sub):
    for r, c in enumerate(lab.split()): R[i, CL.index(c)] = [1, .45, .25][r]
top = np.argsort(-(PT + 0.05 * R), 1)[:, :3]
pd.DataFrame({"id": ids, "label": [" ".join(CL[j] for j in r) for r in top]}).to_csv(out, index=False)
pk04 = pd.read_csv(os.path.join(ROOT, "submissions", "sub_pk04_members_graph.csv")).label.str[:3].values
print(f"wrote {out}: top-1 changed vs pk04 {np.mean(np.array([CL[j] for j in top[:, 0]]) != pk04):.3f}")
