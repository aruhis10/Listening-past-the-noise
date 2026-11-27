"""Average v4ust over seed runs (outer folds fixed at 42) into one artifact: artifacts/bag_v4ust.joblib, model ldaprop2.v4ust.
Usage: python src/make_bag_artifact.py MED_DIR TAG [TAG ...]   (decoupled_v4 = the seed-42 run)"""
import os, sys, joblib, numpy as np
med, tags = sys.argv[1], sys.argv[2:]; m = "ldaprop2.v4ust"
arts = [joblib.load(os.path.join(med, "artifacts", t + ".joblib")) for t in tags]
y = arts[0]["y_checked"]
for a, t in zip(arts, tags): assert (a["y_checked"] == y).all() and list(a["classes"]) == list(arts[0]["classes"]), t
nz = lambda p: np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(1, keepdims=True)
wc = 1 / np.bincount(y, minlength=41)[y]
def score(p):
    r = (p > p[np.arange(len(y)), y][:, None]).sum(1); return (np.where(r < 3, 1 / (r + 1), 0) * wc).sum() / wc.sum()
for a, t in zip(arts, tags): print(f"  {t:22s} uniform {score(a['oof'][m]):.4f}")
oof = sum(nz(a["oof"][m]) for a in arts) / len(arts); tst = sum(nz(a["tst"][m]) for a in arts) / len(arts)
print(f"  bag of {len(arts)}: uniform {score(oof):.4f}")
out = {k: arts[0][k] for k in ("y_checked", "classes", "test_ids", "id_col")}; out.update(oof={m: oof}, tst={m: tst})
joblib.dump(out, os.path.join(med, "artifacts", "bag_v4ust.joblib"))
