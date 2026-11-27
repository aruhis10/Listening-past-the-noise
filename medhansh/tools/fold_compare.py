"""Compare a new model with a base model on identical folds, alone and in the pk08g recipe.

pk08g (Prajeet, public 0.87376) mixes v4ust 0.6 with Aruhi's v09 graph 0.4, no fitted
weights. Here both the base and the new candidate are put through that same fixed mix, so
the comparison has no selection step. Members are averaged with equal weights when several
are given (a seed bag or a mixture of model families).

Rule fixed before running: the new mix must beat the base mix by at least +0.005
class-balanced MAP@3 out of fold, be better in at least 4 of 5 folds, and have P(better)
of at least 0.9 in a paired bootstrap over clips.

    python -I tools/fold_compare.py --base decoupled_v4:ldaprop2.v4ust --new skm_v5:ldaprop2.v5s
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", nargs="+", required=True, help="artifact:model members, equal weights")
ap.add_argument("--new", nargs="+", required=True)
ap.add_argument("--graph", default="cache/v09")
ap.add_argument("--new-graph", default=None, help="graph for the new mix (default: --graph)")
ap.add_argument("--mix", type=float, default=0.6, help="weight of the member average; the graph gets the rest")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()

nz = lambda p: np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(1, keepdims=True)  # noqa: E731
ref = joblib.load("artifacts/multiview_noisy.joblib")
y = np.asarray(ref["y_checked"])
ids = list(ref["test_ids"])
wc = 1 / np.bincount(y, minlength=41)[y]
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
arts = {}


def load(member):
    tag, m = member.split(":")
    if tag not in arts:
        arts[tag] = joblib.load(os.path.join("artifacts", tag + ".joblib"))
        assert np.array_equal(arts[tag]["y_checked"], y) and list(arts[tag]["test_ids"]) == ids, tag
    return nz(np.asarray(arts[tag]["oof"][m])), nz(np.asarray(arts[tag]["tst"][m]))


def avg(members):
    O, T = zip(*(load(m) for m in members))
    return sum(O) / len(O), sum(T) / len(T)


def ap_rows(p):
    r = (p > p[np.arange(len(y)), y][:, None]).sum(1)
    return np.where(r < 3, 1 / (r + 1), 0)


def score(p, idx=None):
    idx = np.arange(len(y)) if idx is None else idx
    return (ap_rows(p)[idx] * wc[idx]).sum() / wc[idx].sum()


Gb_o, Gb_t = nz(np.load(a.graph + "_oof620.npy")), nz(np.load(a.graph + "_test.npy"))
ng = a.new_graph or a.graph
Gn_o, Gn_t = nz(np.load(ng + "_oof620.npy")), nz(np.load(ng + "_test.npy"))
(bo, bt), (no, nt) = avg(a.base), avg(a.new)
rng = np.random.default_rng(0)
for name, B, N, Bt, Nt in [("alone", bo, no, bt, nt),
                           (f"mixed {a.mix:.1f} with the graph", a.mix * bo + (1 - a.mix) * Gb_o,
                            a.mix * no + (1 - a.mix) * Gn_o, a.mix * bt + (1 - a.mix) * Gb_t,
                            a.mix * nt + (1 - a.mix) * Gn_t)]:
    fb = np.array([score(B, va) for _, va in folds])
    fn = np.array([score(N, va) for _, va in folds])
    db, dn = ap_rows(B), ap_rows(N)
    diffs = []
    for _ in range(a.boot):
        s = rng.integers(0, len(y), len(y))
        diffs.append(((dn[s] - db[s]) * wc[s]).sum() / wc[s].sum())
    diffs = np.array(diffs)
    t1 = (Bt.argmax(1) == Nt.argmax(1)).mean()
    print(f"{name}: base {score(B):.4f}  new {score(N):.4f}  diff {score(N) - score(B):+.4f}  "
          f"folds better {(fn > fb).sum()}/5  P(better) {np.mean(diffs > 0):.2f}  "
          f"95% CI {np.percentile(diffs, 2.5):+.4f}..{np.percentile(diffs, 97.5):+.4f}  "
          f"test top-1 same {t1:.3f}")
    print(f"   per fold diff {np.round(fn - fb, 4)}")
