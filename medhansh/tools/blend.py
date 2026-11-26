"""Blend the out-of-fold / test probabilities of several runs into one submission.

    python -I tools/blend.py --tags em_lin w005_lin --out blend_em_w005
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from p4.ensemble import evaluate, finalize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--objective", default=None,
                help="comma list of evaluations to optimise, e.g. uniform (default: from the runs)")
ap.add_argument("--nested", type=int, default=0,
                help="repeats of a 2-fold nested check of the blend procedure (0 = off)")
ap.add_argument("--equal", nargs="+", default=None,
                help="use an equal-weight average of these tag:model keys instead of greedy")
ap.add_argument("--test-source", default="cv", choices=["cv", "full"],
                help="test predictions from the 5-fold models (cv) or the full-data refit "
                     "(full; needs run.py --full-only first)")
a = ap.parse_args()

arts = [joblib.load(f"artifacts/{t}.joblib") for t in a.tags]
ref = arts[0]
for t, art in zip(a.tags, arts):
    assert np.array_equal(art["y_checked"], ref["y_checked"]), f"{t}: checked rows differ"
    assert list(art["classes"]) == list(ref["classes"]), f"{t}: classes differ"
    assert np.array_equal(art["test_ids"], ref["test_ids"]), f"{t}: test ids differ"

oof = {f"{t}:{m}": art["oof"][m] for t, art in zip(a.tags, arts) for m in art["oof"]}
src = "tst_full" if a.test_source == "full" else "tst"
tst = {f"{t}:{m}": art[src][m] for t, art in zip(a.tags, arts) for m in art.get(src, {})}
yc, evals, keys = ref["y_checked"], ref["evals"], ref["objective"]
if a.objective:
    keys = tuple(a.objective.split(","))
for k, v in oof.items():
    s = evaluate(v, yc, evals)
    print(f"  {k:32s} " + " ".join(f"{n}={x:.4f}" for n, x in s.items()))
if a.nested:  # honest estimate: fit blend weights on one half, score the other
    from sklearn.model_selection import StratifiedKFold

    from p4.ensemble import blend as _blend, greedy_ensemble
    from p4.metrics import map_at_k
    cnt = np.bincount(yc, minlength=len(ref["classes"])).astype(float)
    scores = []
    for seed in range(a.nested):
        for fit_idx, ev_idx in StratifiedKFold(2, shuffle=True, random_state=seed).split(yc, yc):
            sub_evals = {k: (None if w is None else w[fit_idx], pr) for k, (w, pr) in evals.items()}
            wts = greedy_ensemble({k: v[fit_idx] for k, v in oof.items()}, yc[fit_idx], sub_evals, keys)
            p = _blend({k: v[ev_idx] for k, v in oof.items()}, wts)
            scores.append(map_at_k(yc[ev_idx], p, w=1.0 / cnt[yc[ev_idx]]))
    best_single = max(oof, key=lambda k: map_at_k(yc, oof[k], w=1.0 / cnt[yc]))
    print(f"NESTED uniform MAP@3 of the blend procedure: {np.mean(scores):.4f} "
          f"(+/- {np.std(scores) / np.sqrt(len(scores)):.4f}); best single model in-sample: "
          f"{best_single} {map_at_k(yc, oof[best_single], w=1.0 / cnt[yc]):.4f}")
priors = dict(ref["variant_priors"])
for art in arts[1:]:  # keep an EM mix estimate if any run has one
    priors.update({k: v for k, v in art["variant_priors"].items() if k not in priors})
if a.equal:  # equal weights on the listed models (keeps finalize's greedy out of it)
    missing = [k for k in a.equal if k not in oof]
    assert not missing, f"unknown models: {missing}"
    oof = {"equal": sum(oof[k] for k in a.equal) / len(a.equal)}
    tst = {"equal": sum(tst[k] for k in a.equal) / len(a.equal)}
res = finalize(oof, tst, yc, ref["classes"], evals, keys, priors,
               ref["test_ids"], ref["id_col"], a.out)
joblib.dump(dict(oof={a.out: res["ens_oof"]}, tst={a.out: res["variants"]["uniform"]},
                 y_checked=yc, classes=ref["classes"], evals=evals, objective=keys,
                 variant_priors=priors, test_ids=ref["test_ids"], id_col=ref["id_col"],
                 variants=res["variants"], weights=res["weights"],
                 temperature=res["temperature"], args=vars(a)),
            f"artifacts/{a.out}.joblib")
print("BLEND " + " ".join(f"{n}={x:.4f}" for n, x in res["scores"].items())
      + f" objective={res['objective']:.4f}")
print("weights", {k: round(v, 3) for k, v in res["weights"].items()})
print("Saerens test-prior L1 to: " + " ".join(f"{k}={v:.3f}" for k, v in res["pi_test_l1"].items()))
print(f"submissions/{a.out}_{{{','.join(res['variants'])}}}.csv")
