"""Compare two model pools with Prajeet's nested member blend (src/fit_blend_members.py on
prajeet/blend-fusion, used for his pk04 and pk07 submissions), on identical folds.

Every member has out-of-fold probabilities on the 620 checked clips from run.py's folds
(StratifiedKFold(5, shuffle=True, random_state=42)) plus test probabilities. The blend is
greedy forward selection with replacement (Caruana) on a linear average, objective
class-balanced (uniform) MAP@3: at least 5 picks, then stop as soon as a pick does not
improve. Nested: the weights are picked on 4 folds and scored on the 5th, for both pools,
so the per-fold and per-clip differences between the pools are honest.

Pool A is pk07's pool (the 5 final_top5 members, 8 six-view-era members and the v09 graph).
Pool B adds the members given with --extra (or, with --extra auto, every other 5-fold
ldaprop2 model whose out-of-fold score is at least --auto-min).

Test files: Sinkhorn balance 0.5, then +anchor * [1, .45, .25] toward the ranks of the
anchor submission (pk07 used the submitted final_top5 with anchor 0.05).

    python -I tools/pool_blend.py --graph cache/v09 --extra auto --out submissions/r5_all28.csv \
        --compare <team-repo>/submissions/sub_pk07_pool14_blend.csv
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from p4.priors import sinkhorn_balance  # noqa: E402

PK07 = ["multiview_noisy:ldaprop2.v4", "multiview_noisy:ldaprop2.v4a7",
        "multiview_sweep:ldaprop2.v4k35", "multiview_sweep:ldaprop2.fvsplit",
        "multiview_classrel:ldaprop2.v4",
        "decoupled_T:ldaprop2.v6Tu", "decoupled_T:ldaprop2.v6Tust",
        "decoupled_v4:ldaprop2.v4u", "decoupled_v4:ldaprop2.v4ust",
        "views_T:ldaprop2.v5T", "views_T:ldaprop2.v6Tst",
        "selftrain_v4:ldaprop2.st50", "selftrain_v4:ldaprop2.st25"]
NOT_5FOLD = {"lc_3fold", "lc_10fold", "ho_v4u", "ho_v6Tu"}
CL = [f"C{i:02d}" for i in range(1, 42)]

ap = argparse.ArgumentParser()
ap.add_argument("--graph", default="cache/v09", help="prefix of <p>_oof620.npy / <p>_test.npy")
ap.add_argument("--extra", nargs="*", default=["auto"])
ap.add_argument("--auto-min", type=float, default=0.86)
ap.add_argument("--anchor-csv", default="submissions/final_top5_uniform_bal0.5.csv")
ap.add_argument("--anchor", type=float, default=0.05)
ap.add_argument("--balance", type=float, default=0.5)
ap.add_argument("--out", default="submissions/pool_blend.csv")
ap.add_argument("--compare", nargs="*", default=[], help="CSV files to report top-1 agreement with")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()

nz = lambda p: np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(1, keepdims=True)  # noqa: E731
ref = joblib.load("artifacts/multiview_noisy.joblib")
y = np.asarray(ref["y_checked"])
ids = list(ref["test_ids"])
wc = 1 / np.bincount(y, minlength=41)[y]
allidx = np.arange(len(y))


def ap_rows(p, idx):
    r = (p[idx] > p[idx, y[idx]][:, None]).sum(1)
    return np.where(r < 3, 1 / (r + 1), 0)


def score(p, idx):
    return (ap_rows(p, idx) * wc[idx]).sum() / wc[idx].sum()


arts = {}


def load(member):
    tag, m = member.split(":")
    if tag not in arts:
        arts[tag] = joblib.load(os.path.join("artifacts", tag + ".joblib"))
        assert np.array_equal(arts[tag]["y_checked"], y) and list(arts[tag]["test_ids"]) == ids, tag
    return nz(np.asarray(arts[tag]["oof"][m])), nz(np.asarray(arts[tag]["tst"][m]))


O, T = {}, {}
for mem in PK07:
    O[mem], T[mem] = load(mem)
O["G_graph"], T["G_graph"] = nz(np.load(a.graph + "_oof620.npy")), nz(np.load(a.graph + "_test.npy"))
pool_a = list(O)

extra = []
if a.extra == ["auto"]:
    for f in sorted(glob.glob(os.path.join("artifacts", "*.joblib"))):
        tag = os.path.basename(f)[:-7]
        if tag in NOT_5FOLD:
            continue
        art = arts.get(tag) or joblib.load(f)
        if "oof" not in art or "y_checked" not in art or not np.array_equal(art["y_checked"], y):
            continue
        for m in art["oof"]:
            mem = f"{tag}:{m}"
            if m.startswith("ldaprop2") and mem not in O and m in art.get("tst", {}):
                if score(nz(np.asarray(art["oof"][m])), allidx) >= a.auto_min:
                    extra.append(mem)
else:
    extra = a.extra
for mem in extra:
    O[mem], T[mem] = load(mem)
pool_b = pool_a + extra

print(f"pool A (pk07's pool): {len(pool_a)} members; pool B adds {len(extra)}")
for n in pool_b:
    print(f"  {'B ' if n in extra else 'A '}{n:36s} OOF uniform {score(O[n], allidx):.4f}")


def greedy(names, idx, steps=25):
    cnt = {n: 0 for n in names}
    acc = np.zeros_like(O[names[0]])
    best = -1
    for s in range(steps):
        c = max(names, key=lambda n: score((acc + O[n]) / (s + 1), idx))
        new = score((acc + O[c]) / (s + 1), idx)
        if s >= 5 and new <= best:
            break
        acc += O[c]
        cnt[c] += 1
        best = max(best, new)
    tot = sum(cnt.values())
    return {n: v / tot for n, v in cnt.items() if v}


mix = lambda w, D: sum(v * D[n] for n, v in w.items())  # noqa: E731
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
nested = {}
for name, pool in [("A", pool_a), ("B", pool_b)]:
    P = np.zeros_like(O[pool[0]])
    for tr, va in folds:
        P[va] = mix(greedy(pool, tr), O)[va]
    nested[name] = P
fa = np.array([score(nested["A"], va) for _, va in folds])
fb = np.array([score(nested["B"], va) for _, va in folds])
print(f"NESTED uniform MAP@3: pool A {score(nested['A'], allidx):.4f}, pool B {score(nested['B'], allidx):.4f}")
print(f"  per fold A {np.round(fa, 4)}")
print(f"  per fold B {np.round(fb, 4)}")
print(f"  B - A per fold {np.round(fb - fa, 4)}  (B better in {(fb > fa).sum()} of 5)")

# paired bootstrap over clips (class-weighted, same resample for both pools)
da, db = ap_rows(nested["A"], allidx), ap_rows(nested["B"], allidx)
rng = np.random.default_rng(0)
diffs = []
for _ in range(a.boot):
    s = rng.integers(0, len(y), len(y))
    diffs.append(((db[s] - da[s]) * wc[s]).sum() / wc[s].sum())
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"  paired bootstrap B - A: mean {np.mean(diffs):+.4f}, 95% CI {lo:+.4f}..{hi:+.4f}, "
      f"P(B > A) {np.mean(np.array(diffs) > 0):.2f}")
changed = (nested["A"].argmax(1) != nested["B"].argmax(1)).mean()
print(f"  nested top-1 differs between pools on {changed:.1%} of checked clips")

sub = pd.read_csv(a.anchor_csv, dtype={"id": str}).set_index("id")["label"].loc[ids]
R = np.zeros((len(ids), 41))
for i, lab in enumerate(sub):
    for r, c in enumerate(lab.split()):
        R[i, CL.index(c)] = [1, .45, .25][r]


def write(w, out):
    P = sinkhorn_balance(nz(mix(w, T)), strength=a.balance)
    top = np.argsort(-(P + a.anchor * R), 1)[:, :3]
    df = pd.DataFrame({"id": ids, "label": [" ".join(CL[j] for j in r) for r in top]})
    ss = pd.read_csv(os.path.join("data", "sample_submission.csv"), dtype={"id": str})
    assert list(df.columns) == list(ss.columns) and list(df["id"]) == list(ss["id"]) and len(df) == 1592
    assert df["label"].map(lambda s: len(set(s.split())) == 3).all()
    df.to_csv(out, index=False)
    json.dump(w, open(out.replace(".csv", "_weights.json"), "w"), indent=1)
    return df


outs = {}
for name, pool, out in [("A", pool_a, a.out.replace(".csv", "_poolA.csv")), ("B", pool_b, a.out)]:
    w = greedy(pool, allidx)
    print(f"pool {name} full-data weights: {json.dumps({k: round(v, 3) for k, v in w.items()})} "
          f"(in-sample {score(mix(w, O), allidx):.4f})")
    outs[name] = write(w, out)
    print(f"  wrote {out}")
t1 = lambda df: df["label"].str.split().str[0].values  # noqa: E731
print(f"top-1 agreement pool A vs pool B test files: {np.mean(t1(outs['A']) == t1(outs['B'])):.3f}")
for c in a.compare:
    o = pd.read_csv(c, dtype={"id": str}).set_index("id").loc[ids].reset_index()
    print(f"top-1 agreement with {os.path.basename(c)}: pool A {np.mean(t1(outs['A']) == t1(o)):.3f}, "
          f"pool B {np.mean(t1(outs['B']) == t1(o)):.3f}")
