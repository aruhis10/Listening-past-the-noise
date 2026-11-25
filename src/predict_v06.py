"""Submission v06: equal-weight log-blend of six models trained on the FULL train set:
B, A, D, F (original features), F_trim (silence-trimmed), F_pcen (trimmed + PCEN-filtered frames).
No tuned weights (tuning on the 434 OOF clips overfit). Nested OOF vs v03 +0.013 plain, holdout +0.021.
Needs work/{full_train,test}/features, work/{full_train,test}_trim, work/{full_train,test}_pcen; reuses
work/test_probs/{B,A,F,F_trim}.npy from v04/v05 and fills in D and F_pcen.
Usage: python src/predict_v06.py submissions/sub_v06_blend6_equal.csv"""
import os, sys, time, importlib.util
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox")); sys.path.insert(0, os.path.join(ROOT, "arena", "blends"))
import kit  # noqa
from blend import _load_isolated  # noqa
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "submissions", "sub_v06_blend6_equal.csv")
PD = os.path.join(ROOT, "work", "test_probs"); W = os.path.join(ROOT, "work")
train = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); test_ids = list(pd.read_csv(os.path.join(ROOT, "data", "test.csv")).id)
AU_TR, AU_TE = (os.path.join(ROOT, "data", "audio", "audio", s) for s in ("train", "test"))

def make(name, load, tr_dir, te_dir):
    f = os.path.join(PD, name + ".npy")
    if os.path.exists(f): return
    t = time.time(); m = load(); m.fit(train, AU_TR, tr_dir)
    P = np.asarray(m.predict_proba(test_ids, AU_TE, te_dir), float)
    assert P.shape == (len(test_ids), 41) and np.isfinite(P).all()
    np.save(f, P / P.sum(1, keepdims=True)); print(f"{name} fit+predict {time.time()-t:.0f}s", flush=True)

def load_F():
    spec = importlib.util.spec_from_file_location("F_sol_v06", os.path.join(ROOT, "arena", "agent_F", "solution.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

make("D", lambda: _load_isolated("agent_D"), os.path.join(W, "full_train", "features"), os.path.join(W, "test", "features"))
make("F_pcen", load_F, os.path.join(W, "full_train_pcen"), os.path.join(W, "test_pcen"))
MEM = ["B", "A", "D", "F", "F_trim", "F_pcen"]
L = lambda n: np.log(np.clip(np.load(os.path.join(PD, n + ".npy")), 1e-6, 1))
P = np.exp(sum(L(m) for m in MEM) / len(MEM)); P /= P.sum(1, keepdims=True)
np.save(out.replace(".csv", "_proba.npy"), P)
sub = pd.DataFrame({"id": test_ids, "label": [" ".join(kit.CLASSES[j] for j in r) for r in kit.top3(P)]})
ss = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"))
assert list(sub.columns) == list(ss.columns) and (sub.id.values == ss.id.values).all() and len(sub) == 1592
assert sub.label.str.split().str.len().eq(3).all()
sub.to_csv(out, index=False)
for v in ["sub_v03_blend_BAF", "sub_v05_blend_BA_Ftrim"]:
    o = pd.read_csv(os.path.join(ROOT, "submissions", v + ".csv"))
    print(f"top-1 same as {v}: {(o.label.str[:3] == sub.label.str[:3]).mean():.3f}")
print(f"wrote {out} (1592 rows, format OK)")
