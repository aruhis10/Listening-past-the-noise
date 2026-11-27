"""Which class mix does the test set have? Compare the mean predicted
(uniform-prior) class distribution with candidate mixes, and calibrate the
estimator on the checked out-of-fold rows, whose true mix is known.

    python -I tools/test_prior.py --tag classrel_sweep
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from p4.ensemble import blend  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
a = ap.parse_args()

art = joblib.load(f"artifacts/{a.tag}.joblib")
yc = art["y_checked"]
c = len(art["classes"])
priors = art["variant_priors"]
uniform, trainmix = priors["uniform"], priors["trainmix"]
oof = blend(art["oof"], art["weights"])
tst = blend(art["tst"], art["weights"])
checkedmix = np.bincount(yc, minlength=c) / len(yc)


def describe(name, est, truth=None):
    d = {k: np.abs(est - v).sum() for k, v in
         (("uniform", uniform), ("trainmix", trainmix), ("checkedmix", checkedmix))}
    line = f"{name:28s} L1 to " + " ".join(f"{k}={v:.3f}" for k, v in d.items())
    if truth is not None:
        line += f" | corr with truth={np.corrcoef(est, truth)[0, 1]:.3f}"
    print(line)


describe("checked OOF (truth=checkedmix)", oof.mean(0), checkedmix)
describe("test mean posterior", tst.mean(0))
print(f"corr(test estimate, trainmix)={np.corrcoef(tst.mean(0), trainmix)[0, 1]:.3f}  "
      f"corr(test estimate, checkedmix)={np.corrcoef(tst.mean(0), checkedmix)[0, 1]:.3f}")
# Method of moments with the model's own biases: what the test estimate should
# look like if the test mix were X = OOF mean posterior with rows re-weighted to X.
cnt = np.bincount(yc, minlength=c).astype(float)
est = tst.mean(0)
for name, mix in (("uniform", uniform), ("trainmix", trainmix), ("checkedmix", checkedmix)):
    w = mix[yc] / cnt[yc]
    expected = (oof * w[:, None]).sum(0) / w.sum()
    print(f"if test mix = {name:10s}: expected estimate L1 to actual={np.abs(expected - est).sum():.3f} "
          f"corr={np.corrcoef(expected, est)[0, 1]:.3f}")
rare = checkedmix > 1.5 / c
print(f"share of rare-7 classes: checkedmix={checkedmix[rare].sum():.3f} "
      f"trainmix={trainmix[rare].sum():.3f} uniform={uniform[rare].sum():.3f} "
      f"| checked-OOF estimate={oof.mean(0)[rare].sum():.3f} test estimate={tst.mean(0)[rare].sum():.3f}")
