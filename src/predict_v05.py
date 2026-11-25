"""Submission v05: log-blend B .33 / A .11 / F_trim .56, where F_trim = agent F trained on silence-trimmed,
repeat-padded (>=1 s) features (arena/prep/featurize_trim.py). B and A test probabilities are reused from v04's
full-train run (work/test_probs/{B,A}.npy). Usage: python src/predict_v05.py submissions/sub_v05_blend_BA_Ftrim.csv
"""
import os, sys, time, importlib.util
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox"))
import kit  # noqa

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "submissions", "sub_v05_blend_BA_Ftrim.csv")
PD = os.path.join(ROOT, "work", "test_probs")
train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test_ids = list(pd.read_csv(os.path.join(ROOT, "data", "test.csv")).id)

f = os.path.join(PD, "F_trim.npy")
if not os.path.exists(f):
    t = time.time()
    spec = importlib.util.spec_from_file_location("F_sol_v05", os.path.join(ROOT, "arena", "agent_F", "solution.py"))
    F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
    F.fit(train, os.path.join(ROOT, "data", "audio", "audio", "train"), os.path.join(ROOT, "work", "full_train_trim"))
    P = np.asarray(F.predict_proba(test_ids, os.path.join(ROOT, "data", "audio", "audio", "test"), os.path.join(ROOT, "work", "test_trim")), float)
    assert P.shape == (len(test_ids), 41) and np.isfinite(P).all()
    np.save(f, P / P.sum(1, keepdims=True)); print(f"F_trim fit+predict {time.time()-t:.0f}s", flush=True)

L = lambda n: np.log(np.clip(np.load(os.path.join(PD, n + ".npy")), 1e-6, 1))
P = np.exp(.33 * L("B") + .11 * L("A") + .56 * L("F_trim")); P /= P.sum(1, keepdims=True)
np.save(out.replace(".csv", "_proba.npy"), P)
sub = pd.DataFrame({"id": test_ids, "label": [" ".join(kit.CLASSES[j] for j in r) for r in kit.top3(P)]})
ss = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"))
assert list(sub.columns) == list(ss.columns) and (sub.id.values == ss.id.values).all() and len(sub) == 1592
assert sub.label.str.split().str.len().eq(3).all()
sub.to_csv(out, index=False)
v03 = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v03_blend_BAF.csv"))
print(f"wrote {out} (1592 rows, format OK); top-1 same as v03: {(v03.label.str[:3] == sub.label.str[:3]).mean():.3f}")
