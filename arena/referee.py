"""Referee: trains each agent's solution on the full sandbox, predicts the secret holdout, scores MAP@3.
Usage: python arena/referee.py agent_A [agent_B ...]   (also accepts 'blend:agent_A+agent_B')
"""
import os, sys, time, json, re
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox"))
import kit  # noqa: E402

REF = os.path.join(ROOT, "referee")
POOL = os.path.join(REF, "holdout_pool")
PRED_DIR = os.path.join(REF, "preds")
os.makedirs(PRED_DIR, exist_ok=True)
BANNED = re.compile(r"\b(torch|tensorflow|keras|jax|openl3|panns|transformers|whisper|vggish|yamnet|autosklearn|tpot|h2o)\b")
LEAK = re.compile(r"(referee|holdout|data[/\\]|[/\\]test\b|test\.csv)")


def audit(agent):
    d = os.path.join(ROOT, "arena", agent)
    issues = []
    for fn in os.listdir(d):
        if fn.endswith(".py"):
            src = open(os.path.join(d, fn), encoding="utf-8").read()
            code = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
            if BANNED.search(code):
                issues.append(f"{fn}: banned import {BANNED.search(code).group(0)}")
            if LEAK.search(code):
                issues.append(f"{fn}: suspicious path '{LEAK.search(code).group(0)}'")
    return issues


def bootstrap_ci(labels, proba, n=1000, seed=0):
    rng = np.random.RandomState(seed)
    y = np.array([kit.CIDX[l] for l in labels]); t3 = kit.top3(proba)
    per = sum((t3[:, k] == y) / (k + 1) for k in range(3))
    bs = [per[rng.randint(0, len(per), len(per))].mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def run(agent):
    hold = pd.read_csv(os.path.join(REF, "holdout_labels.csv"))
    ids = list(pd.read_csv(os.path.join(POOL, "ids.csv")).id)
    lab = hold.set_index("id").loc[ids].label.values
    if agent.startswith("blend:"):
        parts = agent[6:].split("+")
        ps = [np.load(os.path.join(PRED_DIR, p + ".npy")) for p in parts]
        ps = [p / p.sum(1, keepdims=True) for p in ps]
        proba, rt = np.mean(ps, 0), 0.0
    else:
        issues = audit(agent)
        if issues:
            print(f"[{agent}] AUDIT FLAGS: {issues}")
        mod = kit.load_solution(os.path.join(ROOT, "arena", agent, "solution.py"))
        t = time.time()
        mod.fit(kit.load_train(), kit.AUDIO_DIR, kit.FEAT_DIR)
        proba = np.asarray(mod.predict_proba(ids, os.path.join(POOL, "audio"), os.path.join(POOL, "features")), float)
        rt = time.time() - t
        assert proba.shape == (len(ids), 41)
        np.save(os.path.join(PRED_DIR, agent + ".npy"), proba)
    s = kit.map3(lab, proba); lo, hi = bootstrap_ci(lab, proba)
    top1 = float((kit.top3(proba)[:, 0] == np.array([kit.CIDX[l] for l in lab])).mean())
    res = {"agent": agent, "holdout_map3": round(s, 4), "ci95": [round(lo, 4), round(hi, 4)],
           "top1_acc": round(top1, 4), "runtime_s": round(rt, 1)}
    print(json.dumps(res), flush=True)
    with open(os.path.join(REF, "results.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    return res


if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(a)
