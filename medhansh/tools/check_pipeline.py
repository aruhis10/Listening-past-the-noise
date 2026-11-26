"""Exercise the label strategies, fold loop, ensemble and prior variants on a
synthetic feature matrix with known truth (no audio libraries needed).

    python tools/check_pipeline.py [model,model,...]
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from p4.ensemble import finalize  # noqa: E402
from p4.labels import STRATEGIES, build_training_rows  # noqa: E402
from p4.metrics import map_at_k  # noqa: E402
from p4.models import fit_predict  # noqa: E402
from p4.priors import reweight  # noqa: E402

models = sys.argv[1].split(",") if len(sys.argv) > 1 else ["logreg", "et", "knn"]
cleaner = "logreg" if "lgbm" not in models else "lgbm_clean"
rng = np.random.default_rng(0)
C, D, NOISE = 8, 30, 0.35
centers = rng.normal(0, 0.3, (C, D))  # heavy class overlap, so strategies differ
uniform = np.full(C, 1.0 / C)
pi_u = rng.dirichlet(np.ones(C) * 2)
pi_test = rng.dirichlet(np.ones(C) * 2)


def make(y):
    return centers[y] + rng.normal(0, 1, (len(y), D))


yc = np.repeat(np.arange(C), 20)                 # checked: balanced and clean
Xc = make(yc)
yu = rng.choice(C, 1500, p=pi_u)                 # unchecked: skewed and noisy
Xu = make(yu)
ou = np.where(rng.random(len(yu)) < NOISE, rng.integers(0, C, len(yu)), yu)
yte = rng.choice(C, 600, p=pi_test)              # test: another skewed prior
Xte = make(yte)
classes = np.array([f"C{i:02d}" for i in range(C)])
cfg = dict(w_checked=2.0, w_unchecked=1.0, inner_folds=3, em_rounds=2, em_init="observed",
           filter_topk=3, relabel_conf=0.7, cleaner=cleaner, fast=True)
out_dir = tempfile.mkdtemp()

print(f"models={models} cleaner={cleaner} noise={np.mean(ou != yu):.3f}")
for strategy in STRATEGIES + ["em_checked_init"]:
    s = "em" if strategy == "em_checked_init" else strategy
    cfg["em_init"] = "checked" if strategy == "em_checked_init" else "observed"
    skf = StratifiedKFold(4, shuffle=True, random_state=0)
    oof = {m: np.zeros((len(yc), C)) for m in models}
    tst = {m: np.zeros((len(Xte), C)) for m in models}
    infos = []
    for f, (tr, va) in enumerate(skf.split(Xc, yc)):
        Xf, yf, wf, info = build_training_rows(Xc[tr], yc[tr], Xu, ou, C, s, cfg, seed=f)
        infos.append(info)
        for m in models:
            (pv, pt), prior = fit_predict(m, Xf, yf, wf, [Xc[va], Xte], C, seed=f, fast=True)
            oof[m][va] = reweight(pv, prior, uniform)
            tst[m] += reweight(pt, prior, uniform) / 4
    pis = [i["pi_unchecked"] for i in infos if "pi_unchecked" in i]
    pu = np.mean(pis, 0) if pis else (np.bincount(ou, minlength=C) + 1.0) / (len(ou) + C)
    res = finalize(oof, tst, yc, classes, {"plain": (None, None)}, ("plain",),
                   {"uniform": uniform, "piU": pu}, np.arange(len(yte)), "id",
                   f"chk_{strategy}", out_dir=out_dir)
    test_scores = " ".join(f"{k}={map_at_k(yte, p):.4f}" for k, p in res["variants"].items())
    extra = ""
    if "noise_rate" in infos[0]:
        extra = (f" noise_est={np.mean([i['noise_rate'] for i in infos]):.3f}"
                 f" pi_u_L1={np.abs(pu - pi_u).sum():.3f}")
    print(f"{strategy:16s} CV MAP@3={res['scores']['plain']:.4f} | TEST {test_scores}{extra}")
print(f"(submission files written to {out_dir})")
