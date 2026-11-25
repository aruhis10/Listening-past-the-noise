"""Submission v04: B, A, F trained on the FULL train set -> per-model test probabilities ->
Agent K's level-2 stacker (learned log-weights + prior shift beta=0.15), fitted on the 434-row OOF.
Usage: python src/predict_v04.py submissions/sub_v04_stack_BAF.csv
"""
import os, sys, time, importlib.util
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena", "blends"))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox"))
import kit  # noqa
from blend import _load_isolated  # noqa

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "submissions", "sub_v04_stack_BAF.csv")
PROB_DIR = os.path.join(ROOT, "work", "test_probs"); os.makedirs(PROB_DIR, exist_ok=True)
train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
test_ids = list(pd.read_csv(os.path.join(ROOT, "data", "test.csv")).id)
TR_AUDIO, TR_FEAT = os.path.join(ROOT, "data", "audio", "audio", "train"), os.path.join(ROOT, "work", "full_train", "features")
TE_AUDIO, TE_FEAT = os.path.join(ROOT, "data", "audio", "audio", "test"), os.path.join(ROOT, "work", "test", "features")

probs = {}
for name in ["B", "A", "F"]:
    f = os.path.join(PROB_DIR, f"{name}.npy")
    if os.path.exists(f):
        probs[name] = np.load(f); continue
    t = time.time()
    m = _load_isolated(f"agent_{name}")
    m.fit(train, TR_AUDIO, TR_FEAT)
    P = np.asarray(m.predict_proba(test_ids, TE_AUDIO, TE_FEAT), float)
    assert P.shape == (len(test_ids), 41) and np.isfinite(P).all()
    probs[name] = P / P.sum(1, keepdims=True); np.save(f, probs[name])
    print(f"agent_{name}: fit+predict {time.time()-t:.0f}s", flush=True)

# level-2 stacker fitted on the shared OOF (verified sandbox rows)
spec = importlib.util.spec_from_file_location("k_stacker", os.path.join(ROOT, "arena", "agent_K", "stacker.py"))
stk = importlib.util.module_from_spec(spec); spec.loader.exec_module(stk)
lab = pd.read_csv(os.path.join(kit.OOF_DIR, "ids.csv")).label.values
oof = {n: np.load(os.path.join(kit.OOF_DIR, n + ".npy")) for n in ["B", "A", "F"]}
full_prior = train.label.value_counts(normalize=True).reindex(kit.CLASSES).values
S = stk.Stacker(**{**stk.DEFAULT, "train_prior": full_prior})
S.fit(oof, lab)
print("stacker weights:", dict(zip(S.models, np.round(S.a_ if hasattr(S, "a_") else [], 3))), "beta:", round(float(S.beta_), 3))
P = S.predict(probs)
assert P.shape == (len(test_ids), 41) and np.isfinite(P).all()
np.save(out.replace(".csv", "_proba.npy"), P)

sub = pd.DataFrame({"id": test_ids, "label": [" ".join(kit.CLASSES[j] for j in r) for r in kit.top3(P)]})
ss = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"))
assert list(sub.columns) == list(ss.columns) and (sub.id.values == ss.id.values).all() and len(sub) == 1592
assert sub.label.str.split().str.len().eq(3).all()
sub.to_csv(out, index=False)
v03 = pd.read_csv(os.path.join(ROOT, "submissions", "sub_v03_blend_BAF.csv"))
print(f"wrote {out} (1592 rows, format OK); top-1 same as v03: {(v03.label.str[:3] == sub.label.str[:3]).mean():.3f}")
