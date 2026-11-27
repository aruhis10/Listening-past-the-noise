"""Does a third model family add to pk08g's fixed mix? Nested, on run.py's folds.

base  = m * A + (1 - m) * G        (pk08g: A = v4ust, G = Aruhi's v09 graph, m = 0.6)
mixed = (1 - w) * base + w * E     (E = equal average of the --extra members)

w is chosen from a small grid on 4 folds and scored on the 5th, so the estimate of the whole
procedure (including the choice of w) is honest. Reports the nested score, per-fold
differences, a paired bootstrap, and the w chosen on all folds.

    python -I tools/mix3_nested.py --a decoupled_v4:ldaprop2.v4ust --graph cache/v09 --extra skm_lr:logreg.c02
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--a", nargs="+", required=True, help="artifact:model members of A (equal weights)")
ap.add_argument("--graph", default="cache/v09")
ap.add_argument("--m", type=float, default=0.6)
ap.add_argument("--extra", nargs="+", required=True)
ap.add_argument("--grid", nargs="+", type=float, default=[0, 0.05, 0.1, 0.15, 0.2, 0.3])
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()

nz = lambda p: np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(1, keepdims=True)  # noqa: E731
ref = joblib.load("artifacts/multiview_noisy.joblib")
y = np.asarray(ref["y_checked"])
wc = 1 / np.bincount(y, minlength=41)[y]
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
arts = {}


def load(member):
    tag, m = member.split(":")
    if tag not in arts:
        arts[tag] = joblib.load(os.path.join("artifacts", tag + ".joblib"))
        assert np.array_equal(arts[tag]["y_checked"], y), tag
    return nz(np.asarray(arts[tag]["oof"][m]))


def ap_rows(p):
    r = (p > p[np.arange(len(y)), y][:, None]).sum(1)
    return np.where(r < 3, 1 / (r + 1), 0)


def score(p, idx):
    return (ap_rows(p)[idx] * wc[idx]).sum() / wc[idx].sum()


A = sum(load(m) for m in a.a) / len(a.a)
G = nz(np.load(a.graph + "_oof620.npy"))
E = sum(load(m) for m in a.extra) / len(a.extra)
base = a.m * A + (1 - a.m) * G
allidx = np.arange(len(y))
print(f"A {score(A, allidx):.4f}  G {score(G, allidx):.4f}  E {score(E, allidx):.4f}  base {score(base, allidx):.4f}")
print("in-sample by w: " + "  ".join(f"{w}: {score((1 - w) * base + w * E, allidx):.4f}" for w in a.grid))
nested = np.zeros_like(base)
chosen = []
for tr, va in folds:
    w = max(a.grid, key=lambda w: score((1 - w) * base + w * E, tr))
    chosen.append(w)
    nested[va] = ((1 - w) * base + w * E)[va]
fb = np.array([score(base, va) for _, va in folds])
fn = np.array([score(nested, va) for _, va in folds])
db, dn = ap_rows(base), ap_rows(nested)
rng = np.random.default_rng(0)
diffs = []
for _ in range(a.boot):
    s = rng.integers(0, len(y), len(y))
    diffs.append(((dn[s] - db[s]) * wc[s]).sum() / wc[s].sum())
diffs = np.array(diffs)
print(f"nested: base {score(base, allidx):.4f}  with E {score(nested, allidx):.4f}  "
      f"diff {score(nested, allidx) - score(base, allidx):+.4f}  folds better {(fn > fb).sum()}/5  "
      f"P(better) {np.mean(diffs > 0):.2f}  w chosen per fold {chosen}")
print(f"   per fold diff {np.round(fn - fb, 4)}")
print(f"w chosen on all folds: {max(a.grid, key=lambda w: score((1 - w) * base + w * E, allidx))}")
