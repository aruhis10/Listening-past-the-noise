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
a = ap.parse_args()

arts = [joblib.load(f"artifacts/{t}.joblib") for t in a.tags]
ref = arts[0]
for t, art in zip(a.tags, arts):
    assert np.array_equal(art["y_checked"], ref["y_checked"]), f"{t}: checked rows differ"
    assert list(art["classes"]) == list(ref["classes"]), f"{t}: classes differ"
    assert np.array_equal(art["test_ids"], ref["test_ids"]), f"{t}: test ids differ"

oof = {f"{t}:{m}": art["oof"][m] for t, art in zip(a.tags, arts) for m in art["oof"]}
tst = {f"{t}:{m}": art["tst"][m] for t, art in zip(a.tags, arts) for m in art["tst"]}
yc, evals, keys = ref["y_checked"], ref["evals"], ref["objective"]
for k, v in oof.items():
    s = evaluate(v, yc, evals)
    print(f"  {k:32s} " + " ".join(f"{n}={x:.4f}" for n, x in s.items()))
priors = dict(ref["variant_priors"])
for art in arts[1:]:  # keep an EM mix estimate if any run has one
    priors.update({k: v for k, v in art["variant_priors"].items() if k not in priors})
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
